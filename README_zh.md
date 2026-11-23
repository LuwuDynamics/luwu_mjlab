# luwu_mjlab

**luwu_mjlab** 是[陆吾智能（Luwu Dynamics）](https://www.xgorobot.com/)的 MuJoCo 强化学习训练项目，覆盖 Mini2S、Mini2SW、Lite3、P1、Ranger、Rider2、Hover、TARS 和 RIG Arm。

底层框架 **[mjlab](https://github.com/mujocolab/mjlab)** v1.6.0，融合 Isaac Lab 风格 API 与 GPU 加速的 MuJoCo Warp。本项目在其基础上扩展了陆吾机器人模型和任务配置。

## 效果预览

| 仿真 | 实机 |
|------|------|
| ![xgomini walk sim](doc/gif/xgomini_walk_sim.gif) | ![xgomini walk real](doc/gif/xgomini_walk_real.gif) |
| ![xgomini getup sim](doc/gif/xgomini_getup_sim.gif) | ![xgomini getup real](doc/gif/xgomini_getup_real.gif) |

## 安装

### Linux（Ubuntu 22.04）

系统要求：NVIDIA GPU + 驱动 550+ + Python 3.11。

```bash
conda create -n luwu_mjlab python=3.11
conda activate luwu_mjlab
git clone https://github.com/LuwuDynamics/luwu_mjlab.git
cd luwu_mjlab
pip install -e .
```

验证：

```bash
python scripts/list_envs.py --keyword Mini2S
python scripts/play.py Mini2S-Walk-Flat --agent zero
```

训练：

```bash
python scripts/train.py Mini2S-Walk-Flat --env.scene.num-envs=4096
tensorboard --logdir logs/rsl_rl/mini2s_velocity_walk
```

翻身/恢复任务：

```bash
python scripts/train.py Mini2S-Turn-Flat --env.scene.num-envs=4096
tensorboard --logdir logs/rsl_rl/mini2s_velocity_turn
```

### Windows

前置条件：Windows 10/11 + NVIDIA GPU（≥RTX 20xx）+ ≥16 GB 内存。

**1. 安装 NVIDIA 驱动**

要求 ≥ R570。下载：https://www.nvidia.com/en-us/drivers/ ，选快速安装，重启。

```powershell
nvidia-smi   # 验证：应显示驱动版本、CUDA UMD ≥13.0
```

**2. 安装 Miniconda**

下载：https://docs.anaconda.com/miniconda/install/#windows-installers ，勾选 "Just Me" + "Add to PATH"。新终端验证 `conda --version`。

**3. 创建环境 + 安装 CUDA + PyTorch + 项目**

```cmd
conda create -n luwu_mjlab python=3.11
conda activate luwu_mjlab
conda install -c nvidia cuda-toolkit=13.0.2 cudnn
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
cd <项目根目录>
pip install -e .
```

验证 CUDA：`nvcc --version`（应输出 release 13.0）。
验证 PyTorch：`python -c "import torch; print(torch.cuda.is_available())"`（应输出 True）。

**4. 冒烟测试**

```cmd
python scripts/play.py Mini2S-Walk-Flat --agent zero --num-envs 4
```

> 仿真依赖需成套安装：mjlab 1.6.0、MuJoCo / MuJoCo Warp 3.11.0、warp-lang 1.17.0。`pip install -e .` 会安装这些固定版本。

常见问题：
- CUDA 不可用 → 检查驱动 + `nvidia-smi`
- warp 初始化失败 → `pip show warp-lang` 确认版本 1.17.0
- DLL 加载失败 → 确保 `%CONDA_PREFIX%\Library\bin` 在 PATH 前面

彻底重装：

```cmd
conda deactivate && conda remove -n luwu_mjlab --all
conda create -n luwu_mjlab python=3.11 && conda activate luwu_mjlab
conda install -c nvidia cuda-toolkit=13.0.2 cudnn
pip install torch==2.12 torchvision --index-url https://download.pytorch.org/whl/cu130
cd <项目根目录> && pip install -e .
```

### Google Colab

Colab 提供免费 T4 GPU，无需本地环境即可运行训练和可视化。

**1. 新建笔记本**

打开 [Google Colab](https://colab.research.google.com/)，运行时类型选择 **T4 GPU**。

也可直接打开已配置好的笔记本： [luwu_mjlab_colab.ipynb](https://colab.research.google.com/drive/1JrrJyGF9LYSPqhgQ5k89SmClbh30MRkM?usp=sharing)

**2. 安装项目**

```python
!nvidia-smi
!git clone https://github.com/LuwuDynamics/luwu_mjlab.git
%cd luwu_mjlab
!ls
!pip install -e .
```

安装完成后，重启运行时（菜单 → 运行时 → 重新启动并执行全部，或快捷键 Ctrl+M .）。

**3. 后台训练 + TensorBoard**

```python
%cd luwu_mjlab
!python scripts/train.py Mini2S-Walk-Flat --env.scene.num-envs=4096 > output.log 2>&1 &

%load_ext tensorboard
%tensorboard --logdir logs/rsl_rl/mini2s_velocity_walk
```

## 训练

```bash
python scripts/train.py <任务ID> [--覆盖参数...]

示例:
python scripts/train.py Mini2S-Walk-Flat --env.scene.num-envs 4096
python scripts/train.py Mini2S-Turn-Flat --env.scene.num-envs 4096
```

本项目在 mjlab 中注册了 **18 个任务**。运行 `python scripts/list_envs.py` 可查看任务。训练和回放使用同一个任务 ID。 所有任务均通过 mjlab 的 `ManagerBasedRlEnv` 在 MuJoCo Warp 中运行。

| 任务 ID | 说明 |
|---|---|
| `Mini2S-Walk-Flat` | Mini2S 平地行走速度跟踪 |
| `Mini2S-Turn-Flat` | Mini2S 平地翻身恢复 |
| `Mini2SW-Walk-Flat` | Mini2SW 轮足版平地速度跟踪 |
| `Mini2SW-Turn-Flat` | Mini2SW 轮足版平地翻身恢复 |
| `Lite3-Walk-Flat` | Lite3 平地行走速度跟踪 |
| `P1-Walk-Flat` | P1 平地行走 |
| `P1-Turn-Flat` | P1 平地翻身恢复 |
| `XgoRanger-Velocity-Flat` | Ranger 平地速度跟踪 |
| `XgoRanger-Locomotion-Flat` | Ranger 平地轮足运动控制 |
| `XgoRanger-Recovery-Flat` | Ranger 随机跌落后的翻身恢复 |
| `XgoRanger-Standing-Recovery-Flat` | Ranger 跌倒后恢复站立 |
| `XgoRanger-Forward-Roll-Flat` | Ranger 前滚 |
| `XgoRanger-Backward-Roll-Flat` | Ranger 后滚 |
| `Rider2-Balance-Flat` | Rider2 平地自平衡 |
| `Hover-Balance-Flat` | Hover 双轮自平衡、前后行驶和转向 |
| `Tars-Getup` | TARS 跌倒起身 |
| `RigArm-Recovery-Flat` | RIG Arm 平地随机跌落起身，使用 IMU 观测，屏幕位姿输入默认置零 |
| `RigArm-RepeatedRecovery-Flat` | RIG Arm 连续起身，关节初始角度在限位内均匀随机，单回合 30 秒，每次成功后对头部施加 1.5 N·m 倾倒扭矩和 2 N 向上力，持续 20 ms |

CLI 两阶段解析：第一参数选任务 → 剩余参数覆盖 `TrainConfig`（冻结数据类：`env` + `agent`）。

执行流程：`main() → launch_training() → run_train()`。单卡直接运行，多卡通过 `torchrunx` 分发。

常用参数：

| 参数 | 说明 |
|---|---|
| `--env.scene.num-envs 4096` | 并行环境数 |
| `--agent.max-iterations 10000` | 训练迭代数 |
| `--agent.resume True` | 从最新检查点恢复（regex 匹配） |
| `--motion-file <路径>` | 跟踪任务必填 |
| `--video` | 录制训练视频 |
| `--gpu-ids all` / `[0,1]` | GPU 选择 |

## 验证

```bash

# 加载最新检查点
python scripts/play.py Mini2S-Walk-Flat

通过web网页查看模拟效果，浏览器通过 http://localhost:8080 地址访问
╭────── viser (listening *:8080) ───────╮
│             ╷                         │
│   HTTP      │ http://localhost:8080   │
│   Websocket │ ws://localhost:8080     │
│             ╵                         │
╰───────────────────────────────────────╯

# 指定检查点
python scripts/play.py Mini2S-Walk-Flat \
  --checkpoint-file logs/rsl_rl/mini2s_velocity_walk/2026-xx-xx_xx-xx-xx/model_xx.pt

# 翻身/恢复任务
python scripts/play.py Mini2S-Turn-Flat \
  --checkpoint-file logs/rsl_rl/mini2s_velocity_turn/2026-xx-xx_xx-xx-xx/model_xx.pt

# MDP 健全性检查（零动作静止，无需检查点）
python scripts/play.py Mini2S-Walk-Flat --agent zero
```

## 项目架构

```
scripts/
  train.py              # 统一训练入口
  play.py               # 推理/评估入口
  list_envs.py          # 列出已注册任务
  visualize_terrain.py  # 地形预览

src/
  assets/robots/
    mini2s/               # Mini2S MJCF XML、网格、配置常量
    mini2sw/              # Mini2SW 轮足版
    lite3/                # Lite3
    p1/                   # P1
    xgoranger/            # XGO Ranger
  assets/motions/          # 跟踪任务参考动作文件 (.npz)
  tasks/
    __init__.py            # import_packages() 自动扫描注册
    velocity/              # 速度跟踪运动任务
      velocity_env_cfg.py           # make_velocity_env_cfg() 工厂
      config/
        mini2s_walk/                # Mini2S 平地行走
        mini2s_turn/                # Mini2S 平地翻身/恢复
        mini2sw_walk/               # Mini2SW 平地行走
        mini2sw_turn/               # Mini2SW 平地翻身/恢复
        lite3_walk/                 # Lite3 平地行走
      mdp/                          # observations, rewards, terminations, curriculums, commands
      rl/runner.py                  # VelocityOnPolicyRunner (ONNX 导出)
    tracking/              # 动作模仿跟踪任务（结构同 velocity/）
    recovery/              # Ranger 翻身和起身任务
    hover/                 # Hover 平衡任务
    rider2/
    tars/
```

## 关键依赖

Python **3.11**，全部锁定版本（`setup.py`）：
| 包 | 版本 | 说明 |
|---|---|---|
| `mjlab` | 1.6.0 | RL 环境框架 |
| `mujoco` | 3.11.0 | 物理引擎 |
| `mujoco-warp` | 3.11.0 | GPU 加速 MuJoCo |
| `warp-lang` | 1.17.0 | GPU 计算 DSL |
| `scipy` | ≥1.17.0 | 科学计算 |


## 日志与检查点

新训练结果默认写入仓库内的 `logs/rsl_rl/`，Git 会忽略该目录。可通过 `LUWU_MJLAB_RUNS` 指定目录。Rider2、Hover 和 TARS 的 Warp 任务使用新的观测和控制实现，需要从新的训练运行开始。

- 路径：`logs/rsl_rl/<实验名>/<时间戳>/`；检查点：`model_<迭代数>.pt`
- Mini2S 行走：`logs/rsl_rl/mini2s_velocity_walk/`
- Mini2S 翻身/恢复：`logs/rsl_rl/mini2s_velocity_turn/`
- 配置 YAML 写入 `params/`（恢复时跳过）
- 默认 `MjlabOnPolicyRunner`，`VelocityOnPolicyRunner` 额外支持 ONNX 导出 + wandb

## 相关链接

- [陆吾智能官网](https://www.xgorobot.com/)
- [mjlab 官方仓库](https://github.com/mujocolab/mjlab)
- [mjlab 文档](https://mujocolab.github.io/mjlab/)

Ranger 任务和模型参数见 [Ranger 翻身任务](doc/xgoranger_recovery.md)。
