"""Native mjlab task for RIG Hover on flat ground."""

from pathlib import Path

import mujoco
import torch
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat
from mjlab.viewer import ViewerConfig

from src.tasks.flat_ground import flat_simulation, load_robot_spec, observation_group
from src.tasks.wheel_balance import WheelDriveCfg, balance_events, drive, fallen, velocity_command, velocity_commands

_WHEELS = ("wheel_l", "wheel_r")
_RADIUS = 0.0308


def _spec() -> mujoco.MjSpec:
  return load_robot_spec(Path(__file__).with_name("models") / "hover.xml")


def _actor(env: ManagerBasedRlEnv) -> torch.Tensor:
  data = env.scene["robot"].data
  _, pitch, _ = euler_xyz_from_quat(data.root_link_quat_w)
  rate = data.root_link_ang_vel_b
  wheel = drive(env)
  reference = velocity_command(env)
  return torch.cat((
    pitch[:, None] / 0.15, rate[:, 1:2] / 1.5, rate[:, 2:3] / 2.0,
    10.0 * wheel.encoder_speed.mean(dim=1, keepdim=True),
    10.0 * reference[:, :1], reference[:, 1:2] / 2.0,
    10.0 * wheel.errors[:, :1], wheel.errors[:, 1:2] / 0.5, wheel.errors[:, 3:4] / 0.15,
  ), dim=1)


def _privileged(env: ManagerBasedRlEnv) -> torch.Tensor:
  data = env.scene["robot"].data
  wheel = drive(env)
  wheel_velocity = data.joint_vel[:, wheel.joint_ids]
  relative_height = data.root_link_pos_w[:, 2:3] - env.scene.env_origins[:, 2:3]
  return torch.cat((
    data.projected_gravity_b, data.root_link_lin_vel_b, data.root_link_ang_vel_b,
    wheel_velocity / 30.0, wheel.torque / 0.15, relative_height / _RADIUS, wheel.errors[:, 2:3],
  ), dim=1)


def _balance_tracking(env: ManagerBasedRlEnv) -> torch.Tensor:
  data = env.scene["robot"].data
  velocity = data.root_link_lin_vel_b[:, 0]
  roll, pitch, _ = euler_xyz_from_quat(data.root_link_quat_w)
  pitch_rate, yaw_rate = data.root_link_ang_vel_b[:, 1:3].unbind(dim=1)
  speed_ref, yaw_ref = velocity_command(env).unbind(dim=1)
  speed_error = velocity - speed_ref
  yaw_error = yaw_rate - yaw_ref
  pos_error = drive(env).errors[:, 2]
  turning = (speed_ref.abs() < 0.02) & (yaw_ref.abs() > 0.3)
  reward = (
    0.5
    + 0.8 * torch.exp(-(speed_error / 0.03).square())
    - 0.5 * (speed_error.abs() / 0.15).clamp(max=1.0)
    + 0.8 * torch.exp(-(yaw_error / 0.3).square())
    - 0.6 * (yaw_error.abs() / 2.0).clamp(max=1.0)
    - 0.6 * (pos_error.abs() / 0.15).clamp(max=1.0)
    + 0.3 * torch.exp(-(pos_error / 0.02).square())
    - turning * (0.3 * (velocity.abs() / 0.15).clamp(max=1.0) + 0.1 * pitch_rate.square().clamp(max=4.0))
    - 0.2 * (pitch_rate / 0.5).square().clamp(max=4.0)
    - 0.05 * (roll / 0.1).square()
    - 0.03 * (pitch / 0.15).square()
  )
  return torch.where(env.termination_manager.get_term("fall"), 0.0, reward)


def hover_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  robot = EntityCfg(
    spec_fn=_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, _RADIUS), joint_pos={".*": 0.0}, joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(actuators=(
      XmlActuatorCfg(target_names_expr=_WHEELS, delay_min_lag=2, delay_max_lag=2 if play else 5),
      XmlActuatorCfg(target_names_expr=("head_yaw",)),
    )),
  )
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(num_envs=1 if play else 4096, entities={"robot": robot}),
    sim=flat_simulation(0.001625),
    decimation=4,
    episode_length_s=12.0,
    scale_rewards_by_dt=False,
    viewer=ViewerConfig(lookat=(0.0, 0.0, 0.06), distance=0.35, azimuth=125.0, elevation=-18.0),
    observations={
      "actor": observation_group(balance=ObservationTermCfg(func=_actor, clip=(-5.0, 5.0))),
      "critic": observation_group(balance=ObservationTermCfg(func=_actor, clip=(-5.0, 5.0)), state=ObservationTermCfg(func=_privileged)),
    },
    actions={"wheel_drive": WheelDriveCfg(
      entity_name="robot", joint_names=_WHEELS, wheel_radius=_RADIUS, common_differential=True,
      encoder_period=0.039, encoder_filter_tau=0.1094,
    )},
    commands=velocity_commands(
      play=play, speed=0.15, yaw_rate=2.0, standing_fraction=0.2, duration=(1.0, 4.0),
    ),
    events=balance_events(
      play=play, wheel_names=_WHEELS, tyre_names=("tyre_l", "tyre_r"), pitch_range=(-0.087, 0.087),
    ),
    rewards={
      "balance": RewardTermCfg(func=_balance_tracking, weight=0.1),
      "fall": RewardTermCfg(func=mdp.is_terminated, weight=-2.0),
    },
    terminations={
      "fall": TerminationTermCfg(func=fallen, params={"max_roll": 0.8, "max_pitch": 0.8}),
      "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    },
  )
