# Lite3 直行镜像实验

ClawsGO Science Agent

默认保留原始部署和训练配置。旧版权重无需重新导出。以下命令从仓库根目录运行，需安装原 MuJoCo 部署依赖。

```bash
python deploy/deploy_mujoco/check_lite3_drift.py
PYTHONPATH=rsl_rl:deploy/deploy_mujoco python tests/test_lite3_mirror.py
python deploy/deploy_mujoco/deploy_lite3.py --mirror-mode blend --mirror-weight 0.5 --no-line-hold --xml-path deploy_mujoco/resources/lite3/flat.xml
```

第三条命令打开交互窗口，按 W 前进。`off` 原始，`only` 仅镜像用于反向诊断，`blend` 双分支按权重融合，0.5 等权。去掉 `--no-line-hold` 恢复 YAML 路径控制。镜像要求默认 Lite3 关节轴与顺序、确定性 DreamWaQ、6×45 输入。基准脚本固定原始 PD、航向和仿真参数，分别跑 12 秒，统计后 10 秒速度和起步以来的终点位置。基准不读取命令行覆盖参数。

默认权重平地、1 m/s 时，原始/仅镜像/融合的平均 Vy 分别为 +0.03250、−0.03099、−0.00053 m/s。批推理和单独调用两次的结果存在数值差异。0.5 m/s 时融合后前进约 0.538 m/s，需继续检查低速跟踪。保留原配置，先复测左右横坡、楼梯、转向、推理耗时和跌倒率，勿直接将融合用于实机。

训练已有 `symmetry_loss_coef`，默认 0。可在 `legged_gym/envs/Lite3_Trot/Lite3_Stairs_AMP_config.py` 的 `Lite3_Stairs_AMP_PPO.algorithm` 下显式设为 `0.05`，另开独立训练目录，与相同检查点、同预算系数 0 对照。新损失使用确定性编码，只向 Actor 传递梯度，并保留当前 PPO 动作分布。评估时关闭融合以验证单次推理能力。训练采样、地形课程和环境奖励保持不变。
