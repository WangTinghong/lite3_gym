"""从仓库根目录运行：默认 Lite3 权重与平地基准，开启航向保持，关闭路径补偿。"""

from pathlib import Path
import numpy as np
import torch
import mujoco as mj
import yaml
from deploy_lite3 import run_policy, mirror_history

base = Path('deploy/deploy_mujoco')
c = yaml.safe_load((base / 'configs/lite3.yaml').read_text())
m = mj.MjModel.from_xml_path(str(base / 'resources/lite3/flat.xml'))
m.opt.timestep = 0.005
q0 = np.array(c['default_angles'], np.float32)
assert [m.joint(i).name for i in range(1, 13)] == c['model_joint_names']
torch.set_num_threads(1)
p = torch.jit.load('deploy/pre_train/lite3/policy_dwaq.pt', map_location='cpu').eval()

def state(d):
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, d.qpos[3:7])
    R = mat.reshape(3, 3)
    return np.arctan2(R[1, 0], R[0, 0]), R.T @ d.qvel[:3], -R[2]

@torch.no_grad()
def run(vx, mode):
    d = mj.MjData(m)
    d.qpos[7:] = q0
    mj.mj_forward(m, d)
    cmd = np.zeros(3, np.float32)
    a = np.zeros(12, np.float32)
    hist = np.zeros((6, 45), np.float32)
    target, integral = q0, 0.0
    rows = []
    for i in range(600):
        yaw, _, _ = state(d)
        integral = np.clip(integral - .02*yaw, -.25, .25)
        wz = np.clip(-.8*yaw + .35*integral, -1, 1)
        cmd = .85*cmd + .15*np.array([vx, 0, wz], np.float32)
        for _ in range(4):
            tau = 20*(target-d.qpos[7:]) - .7*d.qvel[6:]
            d.ctrl[:] = np.clip(tau, -30, 30)
            mj.mj_step(m, d)
        yaw, v, g = state(d)
        hist[:-1] = hist[1:].copy()
        hist[-1] = np.r_[cmd*np.array(c['cmd_scale'], np.float32),
                         d.qvel[3:6]*.25, g, d.qpos[7:]-q0, d.qvel[6:]*.05, a]
        x = torch.from_numpy(hist.reshape(1, -1))
        a = run_policy(p, x, 45, True, mirror_mode=mode)[0].numpy()
        if i == 100:
            assert torch.equal(mirror_history(mirror_history(x)), x)
        if i >= 100:
            rows.append([v[0], v[1], np.degrees(yaw), d.qpos[1]])
        target = q0 + .25*a
    r = np.array(rows)
    print(vx, mode, '均值 Vx/Vy/航向度', r[:, :3].mean(0),
          '终点Y和窗口最大绝对Y(m)', r[-1, 3], np.abs(r[:, 3]).max())
    return abs(r[:, 1].mean())


if __name__ == '__main__':
    for speed in [.5, 1.0]:
        baseline = run(speed, 'off')
        run(speed, 'only')
        blend = run(speed, 'blend')
        if speed == 1.0 and blend >= baseline:
            raise RuntimeError('高速融合未降低横漂，请检查权重和仿真版本')
