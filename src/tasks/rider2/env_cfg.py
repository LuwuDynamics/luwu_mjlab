"""Native mjlab balance task for Rider2."""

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

from src.tasks.flat_ground import SlewPositionActionCfg, flat_simulation, load_robot_spec, observation_group
from src.tasks.wheel_balance import WheelDriveCfg, balance_events, drive, fallen, velocity_command, velocity_commands

_WHEELS = ("wheel11", "wheel21")
_LEGS = ("extension12", "extension22")
_RADIUS = 0.0308
_RETRACTED = -0.018


def _spec() -> mujoco.MjSpec:
  return load_robot_spec(Path(__file__).with_name("models") / "rider_measured_cad.xml")


def _actor(env: ManagerBasedRlEnv) -> torch.Tensor:
  data = env.scene["robot"].data
  roll, pitch, _ = euler_xyz_from_quat(data.root_link_quat_w)
  commands = velocity_command(env)
  wheel = drive(env)
  zero = torch.zeros_like(pitch)
  rates = data.root_link_ang_vel_b
  return torch.stack((
    pitch / 0.2, roll / 0.2, rates[:, 1] / 3.0, rates[:, 0] / 3.0, rates[:, 2] / 3.0,
    wheel.encoder_speed[:, 0] / 0.3, wheel.encoder_speed[:, 1] / 0.3,
    zero, zero, zero, commands[:, 0] / 0.21, commands[:, 1], zero,
    zero, zero, zero, zero, -wheel.errors[:, 3] / 0.3,
  ), dim=1)


def _state(env: ManagerBasedRlEnv) -> torch.Tensor:
  data = env.scene["robot"].data
  return torch.cat((
    data.projected_gravity_b, data.root_link_lin_vel_b, data.joint_pos, data.joint_vel / 20.0,
    env.action_manager.action,
  ), dim=1)


def _balance_tracking(env: ManagerBasedRlEnv) -> torch.Tensor:
  data = env.scene["robot"].data
  roll, pitch, _ = euler_xyz_from_quat(data.root_link_quat_w)
  rate = data.root_link_ang_vel_b
  speed_ref, yaw_ref = velocity_command(env).unbind(dim=1)
  speed_error = data.root_link_lin_vel_b[:, 0] - speed_ref
  yaw_error = rate[:, 2] - yaw_ref
  position_error = drive(env).errors[:, 2]
  action = env.action_manager.action.clamp(-1.0, 1.0)
  prev = env.action_manager.prev_action.clamp(-1.0, 1.0)
  older = env.action_manager.prev_prev_action.clamp(-1.0, 1.0)
  return 0.5 * (
    1.0 + torch.exp(-(pitch / 0.2).square()) + torch.exp(-(speed_error / 0.12).square())
    + 2.0 * torch.exp(-(yaw_error / 0.08).square())
    + 1.2 * torch.exp(-(position_error / 0.08).square())
    - 0.25 * (position_error / 0.15).square().clamp(max=100.0)
    - 0.05 * action.square().sum(dim=1)
    - 6.0 * (action - prev).square().sum(dim=1)
    - 3.0 * (action - 2.0 * prev + older).square().sum(dim=1)
    - 0.5 * roll.square() - 0.02 * rate[:, 1].square() - 0.04 * rate[:, 0].square()
  )


def rider2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  robot = EntityCfg(
    spec_fn=_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.0936),
      joint_pos=dict.fromkeys(_WHEELS, 0.0) | dict.fromkeys(_LEGS, _RETRACTED),
      joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(actuators=(
      XmlActuatorCfg(target_names_expr=_WHEELS, delay_min_lag=1, delay_max_lag=1 if play else 5),
      XmlActuatorCfg(target_names_expr=_LEGS, delay_min_lag=1, delay_max_lag=1 if play else 4),
    )),
  )
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(num_envs=1 if play else 4096, entities={"robot": robot}),
    sim=flat_simulation(0.002),
    decimation=3,
    episode_length_s=20.0,
    scale_rewards_by_dt=False,
    viewer=ViewerConfig(lookat=(0.0, 0.0, 0.10), distance=0.55, azimuth=125.0, elevation=-18.0),
    observations={
      "actor": observation_group(balance=ObservationTermCfg(func=_actor, clip=(-5.0, 5.0))),
      "critic": observation_group(
        balance=ObservationTermCfg(func=_actor, clip=(-5.0, 5.0)),
        state=ObservationTermCfg(func=_state),
      ),
    },
    actions={
      "wheel_drive": WheelDriveCfg(
        entity_name="robot", joint_names=_WHEELS, wheel_radius=_RADIUS,
        direction=(1.0, -1.0), command_slew_rate=20000 / 1023, encoder_filter_tau=0.12,
        yaw_integral_gain=0.08,
      ),
      "leg_position": SlewPositionActionCfg(
        entity_name="robot", joint_names=_LEGS, scales=(0.005, 0.005),
        speed_limits=(0.05, 0.05), default_offset=True,
      ),
    },
    commands=velocity_commands(
      play=play, speed=0.21, yaw_rate=1.0, standing_fraction=0.5, duration=(1.5, 8.0),
    ),
    events=balance_events(
      play=play, wheel_names=_WHEELS, tyre_names=("tyre11", "tyre21"), pitch_range=(-0.06, 0.06),
    ),
    rewards={
      "balance": RewardTermCfg(func=_balance_tracking, weight=1.0),
      "fall": RewardTermCfg(func=mdp.is_terminated, weight=-50.0),
    },
    terminations={
      "fall": TerminationTermCfg(func=fallen, params={"max_roll": 0.5, "max_pitch": 0.65, "min_height": 0.045}),
      "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    },
  )
