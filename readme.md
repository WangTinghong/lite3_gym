# DreamWaQ

## Description
This repo contains implementation of the paper [Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning](https://arxiv.org/abs/2301.10602)

## Table of Contents
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
  
## Installation
This repo requires the following packages:
- [Isaac Gym](https://developer.nvidia.com/isaac-gym)
- Legged Gym
- RSL-RL

## 🛠️ 使用指南
### 0. 安装依赖
python环境：3.8
#### Isaacgym 安装

```bash
pip install -e ~/isaacgym/python
```
#### rsl 
```bash
pip install -e ./rsl_rl
```
#### legged_gym
```bash
pip install -e .
```

```bash
    python legged_gym/scripts/train.py --task=go2_stairs --headless
```  

```bash
    python legged_gym/scripts/play_vae.py --task=go2_stairs
```  

## 目前问题
1. 下楼梯不稳定
2. 平地会走歪，鲁棒性差一点