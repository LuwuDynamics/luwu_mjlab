# XgoRanger-Velocity-Flat

简单速度任务，与原 `XgoRanger-Locomotion-Flat` 分开注册、分开保存训练日志。

- 默认腿角 `[-1.1415, 0.2907, -1.1415, 0.2907] rad`，初始 base 高度 `0.157809147 m`。
- Actor **28→128→128→64→6**，critic **31→128→128→64→1**，保持原网络尺寸。
- 指令只有前后速度和转向角速度。原先三个姿态指令槽固定为零以保留输入布局；没有姿态指令滑条。pitch、roll和身高奖励默认开启，目标为水平机身和默认身高。
- 动作：右髋23、右膝22、左髋13、左膝12的位置，以及右轮11、左轮21的纯力矩。腿 scale=0.25，轮 scale=0.15；轮力矩输入、输出和关节合力矩均限幅 ±0.15 N·m。
- 轮机械阻尼0.005、frictionloss0.005、额定转速500 rpm（52.36 rad/s）；超速时仅切断同向驱动力矩，允许反向制动，没有速度环。
- 重力投影保留为观测，两个轮速仅在六关节速度中各出现一次。
- 所有机器人自碰撞关闭。任意非轮部位（机身、大腿、小腿）接地即 terminated 并立即自动重置；轮子接地不失败。
- 30 s 回合，纯超时为 truncation；超时和触地同一控制步发生时，触地失败优先。
- 2 ms 物理步、20 ms 控制步，implicitfast；训练有水平推搡，非轮触地仍立即失败重置。

## 指令课程

前500轮速度、转向指令均为零。500–2000轮线性开放，2000轮达到前后 ±1.0 m/s、转向 ±1.5 rad/s。
每4–8 s重采样：10%样本速度和转向都为零，20%只给前后速度，20%只给左右转向，50%同时给速度和转向。单独指令中前进、后退、左转、右转各约占总样本的10%。课程按训练迭代计数推进，当前36步/迭代；续训改变采样长度时会根据恢复的迭代计数换算环境步数，保持课程进度。前500轮仍全部为零指令。

## 奖励权重

| 项目 | 权重 |
|---|---:|
| track_vx（std=0.20 m/s） | 6 |
| track_yaw（std=0.50 rad/s） | 2 |
| lin_vel_z_l2（机身坐标系上下速度平方） | -1.0 |
| ang_vel_xy_l2（机身roll、pitch角速度平方和，不含yaw） | -0.10 |
| home_pose（std=10°） | 1 |
| wheel_x_alignment（基座系左右轮轴 X 错位绝对值，单位 m） | -50 |
| joint_vel | -0.01 |
| joint_acc | -2.5e-7 |
| joint_limits | -10 |
| action_rate_l2（四腿） | -0.6 |
| wheel_action_rate（双轮） | -0.15 |
| action_target_l2（六维原始动作目标值） | -0.03 |
| wheel_overspeed | -0.01 |
| alive | 0.5 |
| failure | -10，一次性失败惩罚，补偿控制周期缩放 |
| track_pitch（开启，std=15°） | 1 |
| track_roll（开启，std=10°） | 0.5 |
| track_height（开启，std=2.5 cm） | 0.5 |

速度与转向跟踪仅在轮接地且非轮未接地时计奖。其他奖励遵循每控制步乘dt的常规缩放。
前后速度跟踪为 `6*exp(-(vx-vx_cmd)^2/0.20^2)`，转向跟踪为 `2*exp(-(wz-wz_cmd)^2/0.50^2)`。
机身运动惩罚为 `-1.0*vz_body^2` 与 `-0.10*(omega_roll_body^2+omega_pitch_body^2)`，使用真实物理状态，直接约束上下运动和俯仰/横滚摆动，不惩罚yaw角速度。
四腿动作变化惩罚为 `-0.6*sum((a_leg-a_leg_prev)^2)`，双轮变化惩罚为 `-0.15*sum((a_wheel-a_wheel_prev)^2)`；两项分开记录，覆盖全部六维。
动作目标值惩罚为 `-0.03*sum(a_raw^2)`，直接使用缩放和限幅之前的六维原始输出，持续的大幅值同样受罚。
home_pose 为 `exp(-mean((q_leg-q_home)^2)/radians(10)^2)`，采用真实四腿关节角，10°是奖励误差尺度，不是硬限位。
左右轮轴 X 对齐惩罚为 `-50 * abs(dx_base)`，其中 `dx_base=(R_base^T*(p_Rwheel_world-p_Lwheel_world)).x`；轮 body 原点即轮关节轴心。
该项使用真实连杆位姿，覆盖全部速度指令，不乘姿态奖励的速度系数；2 cm错位时加权惩罚为-1。与其他项一样每控制步再乘dt。
`posture_rewards_enabled=False` 时上述三个姿态项原始值严格为零；开启后以pitch=0、roll=0、身高=0.157809147 m为固定目标，仍没有姿态指令输入。
三项都乘指令速度系数：`s=abs(vx_cmd)+abs(yaw_cmd/4)`；`f(s)=1-0.5*clamp((s-0.1)/0.2,0,1)`。
即s≤0.1时为1，s≥0.3时为0.5，中间线性变化。三项默认开启，可用`--env.posture-rewards-enabled False`统一关闭。

## 训练随机化与推搡

腿部和双轮执行器均采样 3–6 个物理步的动作延迟，即 6/8/10/12 ms。
每次重置对整机统一采样质量系数U(0.95,1.05)，所有连杆质量和惯量同比缩放，总质量范围0.6935–0.7665 kg。
同时采样整机COM在基座坐标系的偏移：X/Y/Z各±3 mm；通过机身惯性中心按整机/机身质量比补偿，实现整机的指定偏移。
保留地面摩擦U(0.3,0.7)、角速度均匀噪声 ±0.15 rad/s、重力投影均匀噪声 ±0.03、随机出生位置和yaw。
从全局iteration 1500起，每个回合每8秒施加一次水平随机方向外力脉冲。等效速度增量幅值U(0.2,1.0) m/s，方位角U(0,2π)。
外力为F=当前整机质量×Δv/0.02，严格持续10个2-ms物理步（20 ms）；不重复覆盖速度，不添加外力矩。
轮电机同向驱动截止转速仍为500 rpm（52.36 rad/s），外侧轮半径32 mm，纯滚动速度约1.676 m/s；本次前后指令范围扩大到±1.0 m/s。轮子继续使用纯力矩控制。

```bash
python scripts/train.py XgoRanger-Velocity-Flat --env.scene.num-envs 4096 --agent.num-steps-per-env 36 --agent.max-iterations 10000 --agent.resume False
python scripts/play.py XgoRanger-Velocity-Flat --checkpoint-file /path/to/model.pt --num-envs 1 --viewer viser
```
