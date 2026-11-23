# Ranger locomotion 与运行中起身

任务 `XgoRanger-Locomotion-Flat`；平地、2048 环境、1 ms 物理步、20 ms 控制步、30 s 回合。
大力矩推搡使用 MuJoCo Warp 3.11 的 RK4 积分，通过任务专用配置启用，避免修改框架或其他机器人。
默认腿角 `[-1.2, 0.28, -1.2, 0.28] rad`，顺序为右髋23、右膝22、左髋13、左膝12。
原生 MuJoCo 对轮碰撞圆柱与平面求距得到 base 起始高度 **0.157809147 m**；非轮部位最低间隙 **0.039789101 m**。左右轮几何存在 0.125 mm 高差。

## 策略接口

Actor **28→128→128→64→6**，critic **31→128→128→64→1**，ELU，观测归一化。
动作依次为四腿位置、右轮力矩、左轮力矩：腿目标 `home+0.25*a`，按物理关节范围限幅；轮目标 `clip(0.12*a,-0.12,0.12) N·m`。
轮执行器为原生 `<motor>`，没有速度 PID。每物理步在轮速达到 500 rpm（52.36 rad/s） 时抑制同向驱动力矩，允许反向制动；外部推搡造成的瞬时超速不做非物理 qvel 截断。
轮关节 damping=0.005、frictionloss=0.005。两个轮速仅存在于六关节速度中，不重复添加，不观测连续轮角。

Actor 观测顺序：机身角速度3、重力投影3、指令5、实际 base 高度1、四腿相对角度4、六关节速度6、上一动作6。
指令顺序：前后速度 m/s、转向角速度 rad/s、base 高度 m、pitch rad、roll rad。critic 额外观测机身线速度3。
重力投影只作姿态观测，奖励中没有 upright、重力投影或默认水平姿态惩罚。

## 课程（按训练迭代，48 步/轮）

| 轮数 | 开放范围 |
|---|---|
| 0–499 | 前后/转向/pitch/roll=0，身高固定默认值 |
| 500–2000 | 前后/转向范围线性扩大至 ±0.5 m/s、±2 rad/s |
| 1000–3000 | pitch 从 ±20° 线性扩大至 ±45° |
| 3000 起 | 身高 ±2 cm，roll ±20° |
| 1000–5000 | 推搡最大幅度从 0 线性增大到最大 |

指令每 4–8 s 重采样，10% 样本的速度与转向指令为零。Play 采用完整指令范围，可用 Viser 手动滑条。
课程按恢复后的 common_step_counter/48 推进，恢复训练不重置课程。

## 扰动与起身

每回合每 **10 s** 触发一次。速度和力矩各自独立随机选一个 ±X/±Y/±Z 方向（世界坐标系），幅值在该阶段最大值内均匀随机。
速度为一次线速度增量，最大 **10 m/s**；外力矩最大 **10 N·m**，持续 **40 ms**（两个控制周期），随后显式清零。
部分环境 reset 时只清理对应环境的外力与推搡计时。
倒地、机身触地、低身高都不终止回合；仅 30 s 超时截断，让一次策略持续完成运动、跌倒和恢复。

## 奖励

| 项目 | 权重 | 定义 |
|---|---:|---|
| track_pitch | 8 | pitch 指令误差指数奖励，std=15° |
| track_roll | 1 | roll 指令误差指数奖励，std=10° |
| track_height | 1 | 高度指令误差指数奖励，std=2.5 cm |
| track_vx | 3 | 前后速度误差指数奖励，std=0.25 m/s |
| track_yaw | 2 | 转向角速度误差指数奖励，std=0.75 rad/s |
| nonwheel_contact | -3 | 非轮触地且头部未触地 |
| head_contact | -5 | base_link 机身碰撞体触地；无独立头连杆，按用户确认映射 |
| home_pose | 0.25 | 四腿默认姿态软偏好，std=0.6 rad |
| joint_vel | -0.01 | 四腿速度平方和 |
| joint_acc | -2.5e-7 | 四腿加速度平方和 |
| joint_limits | -10 | 腿软限位超出距离 |
| action_rate_l2 | -0.1 | 六维原始动作变化平方和 |
| wheel_overspeed | -0.01 | 轮速超出500 rpm（52.36 rad/s）部分的平方和 |

所有项遵循 RewardManager 的控制周期缩放，接触罚分为配置权重，不叠加头部与其他非轮接触。
速度/转向跟踪只在轮子接地且非轮部位未接地时计奖，避免飞行速度刷分。
机器人所有活动碰撞体 contype=1、conaffinity=0，地面2/1，关闭连杆自碰撞。

## 运行

```bash
python scripts/train.py XgoRanger-Locomotion-Flat --env.scene.num-envs 2048 --agent.max-iterations 10000 --agent.resume False
python scripts/play.py XgoRanger-Locomotion-Flat --checkpoint-file /path/to/model.pt --num-envs 1 --viewer viser
```

运动控制与翻身恢复使用各自的任务和检查点。足端、pose std、奖励及轮足控制已按该二轮四腿结构配置，不使用四足步态相位。
