"""MuJoCo Warp action, command and state terms for the two balancing robots."""

from dataclasses import dataclass
import math

import torch
from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat

from src.assets.robots.xgoranger.xgoranger_locomotion_constants import WHEEL_TORQUE_LIMIT


@dataclass(kw_only=True)
class WheelDriveCfg(ActionTermCfg):
  joint_names: tuple[str, str]
  wheel_radius: float
  common_differential: bool = False
  direction: tuple[float, float] = (1.0, 1.0)
  torque_gain: float = 0.187
  torque_lag: float = 0.0072
  command_slew_rate: float = math.inf
  encoder_period: float = 0.0
  encoder_filter_tau: float = 0.0
  yaw_integral_gain: float = 0.0

  def build(self, env: ManagerBasedRlEnv) -> "WheelDrive":
    return WheelDrive(self, env)


class WheelDrive(ActionTerm):
  cfg: WheelDriveCfg

  def __init__(self, cfg: WheelDriveCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.joint_ids, _ = self._entity.find_joints(cfg.joint_names, preserve_order=True)
    self._raw = torch.zeros((env.num_envs, 2), device=env.device)
    self.command = torch.zeros_like(self._raw)
    self.torque = torch.zeros_like(self._raw)
    self.encoder_speed = torch.zeros_like(self._raw)
    self.errors = self._raw.new_zeros((env.num_envs, 4))
    self.yaw_correction = self._raw.new_zeros(env.num_envs)
    self.encoder_elapsed = torch.zeros_like(self.yaw_correction)
    self._wanted_torque = torch.zeros_like(self._raw)
    self._direction = self._raw.new_tensor(cfg.direction)
    self._alpha = -math.expm1(-env.physics_dt / cfg.torque_lag)
    self._encoder_alpha = -math.expm1(
      -max(cfg.encoder_period, env.step_dt) / cfg.encoder_filter_tau
    ) if cfg.encoder_filter_tau else 1.0

  @property
  def action_dim(self) -> int:
    return 2

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def reset(self, env_ids=None) -> None:
    self._raw[env_ids] = 0.0
    self.command[env_ids] = 0.0
    self.torque[env_ids] = 0.0
    self.encoder_speed[env_ids] = 0.0
    self.errors[env_ids] = 0.0
    self.yaw_correction[env_ids] = 0.0
    self.encoder_elapsed[env_ids] = 0.0
    self._wanted_torque[env_ids] = 0.0

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw.copy_(actions)
    data = self._entity.data
    dt = self._env.step_dt
    reference = velocity_command(self._env)
    yaw_error = reference[:, 1] - data.root_link_ang_vel_b[:, 2]

    wheels = data.joint_vel[:, self.joint_ids] * self.cfg.wheel_radius
    self.encoder_elapsed.add_(dt)
    sample = self.encoder_elapsed >= self.cfg.encoder_period
    self.encoder_speed.add_(self._encoder_alpha * (wheels - self.encoder_speed) * sample[:, None])
    self.encoder_elapsed.sub_(sample * max(dt, self.cfg.encoder_period))

    speed_error = reference[:, 0] - self.encoder_speed.mean(dim=1)
    true_error = data.root_link_lin_vel_b[:, 0] - reference[:, 0]
    self.errors[:, 0].mul_(math.exp(-dt / 120.0)).add_(speed_error * dt).clamp_(-0.25, 0.25)
    self.errors[:, 1].mul_(math.exp(-dt / 30.0)).add_(yaw_error * dt).clamp_(-1.0, 1.0)
    self.errors[:, 2].mul_(math.exp(-dt / 40.0)).add_(true_error * dt).clamp_(-0.5, 0.5)
    self.errors[:, 3].mul_(math.exp(-dt / 60.0)).sub_(self.errors[:, 2] * dt).clamp_(-1.0, 1.0)

    target = actions.clamp(-1.0, 1.0)
    if self.cfg.common_differential:
      common, difference = target.unbind(dim=1)
      target = torch.stack((common - difference, common + difference), dim=1)
    self.yaw_correction.add_(self.cfg.yaw_integral_gain * dt * yaw_error).clamp_(-0.08, 0.08)
    target = (target - self.yaw_correction[:, None]).clamp(-1.0, 1.0)
    delta = self.cfg.command_slew_rate * dt
    self.command.add_((target - self.command).clamp(-delta, delta))
    self._wanted_torque.copy_(
      (self.cfg.torque_gain * self.command * self._direction).clamp(
        -WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT
      )
    )

  def apply_actions(self) -> None:
    self.torque.lerp_(self._wanted_torque, self._alpha)
    self._entity.set_joint_effort_target(self.torque, joint_ids=self.joint_ids)


def drive(env: ManagerBasedRlEnv) -> WheelDrive:
  term = env.action_manager.get_term("wheel_drive")
  assert isinstance(term, WheelDrive)
  return term


def velocity_command(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.command_manager.get_term("velocity").command[:, (0, 2)]


def velocity_commands(
  *, play: bool, speed: float, yaw_rate: float, standing_fraction: float,
  duration: tuple[float, float],
) -> dict[str, UniformVelocityCommandCfg]:
  return {"velocity": UniformVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=duration,
    rel_standing_envs=1.0 if play else standing_fraction,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-speed, speed), lin_vel_y=(0.0, 0.0), ang_vel_z=(-yaw_rate, yaw_rate),
    ),
  )}


def balance_events(
  *, play: bool, wheel_names: tuple[str, str], tyre_names: tuple[str, str],
  pitch_range: tuple[float, float],
) -> dict[str, EventTermCfg]:
  events = {
    "reset": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
    "root": EventTermCfg(
      func=mdp.reset_root_state_uniform, mode="reset",
      params={
        "pose_range": {"pitch": (0.0, 0.0) if play else pitch_range,
                       "roll": (0.0, 0.0) if play else (-0.025, 0.025),
                       "yaw": (0.0, 0.0) if play else (-math.pi, math.pi)},
        "velocity_range": {},
      },
    ),
  }
  if play:
    return events
  wheels = SceneEntityCfg("robot", joint_names=wheel_names)
  events.update({
    "wheel_damping": EventTermCfg(
      func=mdp.dr.joint_damping, mode="reset",
      params={"asset_cfg": wheels, "ranges": (0.5, 1.8), "operation": "scale"},
    ),
    "wheel_friction": EventTermCfg(
      func=mdp.dr.joint_friction, mode="reset",
      params={"asset_cfg": wheels, "ranges": (0.35, 1.65), "operation": "scale"},
    ),
    "tyre_friction": EventTermCfg(
      func=mdp.dr.geom_friction, mode="reset",
      params={"asset_cfg": SceneEntityCfg("robot", geom_names=tyre_names),
              "ranges": (0.6, 1.25), "operation": "scale", "shared_random": True},
    ),
    "mass": EventTermCfg(
      func=mdp.dr.pseudo_inertia, mode="reset",
      params={"asset_cfg": SceneEntityCfg("robot"), "alpha_range": (0.95, 1.05)},
    ),
    "push": EventTermCfg(
      func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(2.0, 5.0),
      params={"velocity_range": {"x": (-0.09, 0.09), "y": (-0.035, 0.035),
                                 "pitch": (-0.3, 0.3), "yaw": (-0.2, 0.2)}},
    ),
  })
  return events


def fallen(
  env: ManagerBasedRlEnv, max_roll: float, max_pitch: float, min_height: float = 0.0,
) -> torch.Tensor:
  data = env.scene["robot"].data
  roll, pitch, _ = euler_xyz_from_quat(data.root_link_quat_w)
  return ((roll.abs() > max_roll) | (pitch.abs() > max_pitch)
          | (data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] < min_height))
