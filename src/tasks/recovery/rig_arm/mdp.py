"""RIG Arm recovery actions, random drops, and IMU-based recovery logic."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase, ManagerTermBaseCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat

from ..drop_geometry import DropGeometry

PASSIVE_S = 1.0
IMU_GRAVITY_SENSOR = "robot/imu_up"
IMU_GYRO_SENSOR = "robot/imu_ang_vel"
ACTION_RATE_SCHEDULE = "action_rate_schedule"


def passive_steps(env: ManagerBasedRlEnv) -> int:
  return math.ceil(PASSIVE_S / env.step_dt - 1e-9)


@dataclass(kw_only=True)
class PassiveJointPositionActionCfg(JointPositionActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> PassiveJointPositionAction:
    return PassiveJointPositionAction(self, env)


class PassiveJointPositionAction(JointPositionAction):
  """Apply absolute joint angles after an interval with zero servo torque."""

  def __init__(self, cfg: PassiveJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    model = env.sim.mj_model
    ctrl_ids = [model.actuator(f"{cfg.entity_name}/{name}").id for name in self.target_names]
    self.ctrl_ids = torch.tensor(ctrl_ids, device=env.device)
    self.nominal_gain = torch.tensor(model.actuator_gainprm[ctrl_ids], dtype=torch.float32, device=env.device)
    self.nominal_bias = torch.tensor(model.actuator_biasprm[ctrl_ids], dtype=torch.float32, device=env.device)
    self.target_limits = torch.tensor(model.actuator_ctrlrange[ctrl_ids], dtype=torch.float32, device=env.device)
    self.passive_steps = passive_steps(env)

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    self._processed_actions.clamp_(self.target_limits[:, 0], self.target_limits[:, 1])
    enabled = (self._env.episode_length_buf >= self.passive_steps)[:, None, None]
    model = self._env.sim.model
    model.actuator_gainprm[:, self.ctrl_ids] = self.nominal_gain * enabled
    model.actuator_biasprm[:, self.ctrl_ids] = self.nominal_bias * enabled


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def reset_drop(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
  clearance: float, joint_noise: float | None,
) -> None:
  """Sample joint limits when joint_noise is None, then set the drop clearance."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  robot = env.scene["robot"]
  if not hasattr(env, "_rig_arm_drop_geometry"):
    env._rig_arm_drop_geometry = DropGeometry(env)
  limits = robot.data.joint_pos_limits[env_ids]
  lower, upper = limits.unbind(dim=-1)
  if joint_noise is None:
    joint_pos = torch.lerp(lower, upper, torch.rand_like(lower))
  else:
    home = robot.data.default_joint_pos[env_ids]
    joint_pos = (home + torch.empty_like(home).uniform_(-joint_noise, joint_noise)).clamp(lower, upper)
  state = robot.data.default_root_state[env_ids].clone()
  quat = torch.randn((len(env_ids), 4), device=env.device)
  quat = torch.nn.functional.normalize(quat, dim=-1)
  state[:, 3:7] = quat
  state[:, :3] = env.scene.env_origins[env_ids]
  state[:, 2] += clearance - env._rig_arm_drop_geometry.lowest(quat, joint_pos)
  state[:, 7:] = 0.0
  robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)
  robot.write_root_state_to_sim(state, env_ids=env_ids)
  ctrl_ids = robot.indexing.ctrl_ids
  env.sim.model.actuator_gainprm[env_ids[:, None], ctrl_ids] = 0.0
  env.sim.model.actuator_biasprm[env_ids[:, None], ctrl_ids] = 0.0


def joint_angles(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]


def screen_pose(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, enabled: bool) -> torch.Tensor:
  """Screen-center pose, with a fixed six-value input when disabled."""
  if not enabled:
    return env.episode_length_buf.new_zeros((env.num_envs, 6), dtype=torch.float32)
  robot = env.scene[asset_cfg.name].data
  screen, imu = asset_cfg.site_ids
  xyz = robot.site_pos_w[:, screen] - env.scene.env_origins
  rpy = torch.stack(euler_xyz_from_quat(robot.site_quat_w[:, imu]), dim=1)
  return torch.cat((xyz, rpy), dim=1)


def _joint_error(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  home = env.scene[asset_cfg.name].data.default_joint_pos[:, asset_cfg.joint_ids]
  return joint_angles(env, asset_cfg) - home


def home_pose(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, std: float) -> torch.Tensor:
  return torch.exp(-_joint_error(env, asset_cfg).square().mean(dim=1) / std**2)


def imu_upright(env: ManagerBasedRlEnv) -> torch.Tensor:
  gravity = mdp.projected_gravity_from_sensor(env, IMU_GRAVITY_SENSOR)
  return (0.5 * (1.0 - gravity[:, 2])).clamp(0.0, 1.0)


def contact_cost(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  found = env.scene[sensor_name].data.found
  return (found > 0).flatten(start_dim=1).any(dim=1).float() / env.step_dt


class HoldHomePose(ManagerTermBase):
  """Require continuous joint and IMU alignment after the passive drop."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self.steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.passive_steps = passive_steps(env)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.steps[slice(None) if env_ids is None else env_ids] = 0

  def __call__(
    self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg,
    tolerance: float, hold_s: float,
  ) -> torch.Tensor:
    pose_ok = (_joint_error(env, asset_cfg).abs() < tolerance).all(dim=1)
    gravity = mdp.projected_gravity_from_sensor(env, IMU_GRAVITY_SENSOR)
    gravity_ok = -gravity[:, 2] > math.cos(tolerance)
    qualified = pose_ok & gravity_ok & (env.episode_length_buf > self.passive_steps)
    self.steps.copy_(torch.where(qualified, self.steps + 1, 0))
    return self.steps > math.floor(hold_s / env.step_dt + 1e-9)


class RepeatedRecoveryBonus(HoldHomePose):
  """Award each completed hold within a single episode."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.recovered = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self.recovered[slice(None) if env_ids is None else env_ids] = False

  def __call__(
    self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg,
    tolerance: float, hold_s: float,
  ) -> torch.Tensor:
    self.recovered.copy_(super().__call__(env, asset_cfg, tolerance, hold_s))
    self.steps.masked_fill_(self.recovered, 0)
    return self.recovered.float() / env.step_dt


class TipAfterRecovery(ManagerTermBase):
  """Apply a head disturbance during the control step following a successful hold."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    if not math.isclose(env.step_dt, cfg.params["duration_s"], rel_tol=0, abs_tol=1e-9):
      raise ValueError("The disturbance duration must equal one control step.")

  def __call__(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg, torque_nm: float, upward_force_n: float, duration_s: float,
  ) -> None:
    bonus = env.reward_manager.get_term_cfg("success_bonus").func
    active = bonus.recovered & ~env.reset_buf
    angle = torch.rand(env.num_envs, device=env.device) * math.tau
    torque = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), dim=-1)
    torque *= torque_nm * active[:, None]
    force = torch.zeros_like(torque)
    force[:, 2] = upward_force_n * active
    env.scene[asset_cfg.name].write_external_wrench_to_sim(
      force[:, None], torque[:, None], body_ids=asset_cfg.body_ids,
    )


def deadline(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (env.episode_length_buf >= env.max_episode_length) & ~env.termination_manager.get_term("success")


def terminal_reward(env: ManagerBasedRlEnv, term_name: str) -> torch.Tensor:
  return env.termination_manager.get_term(term_name).float() / env.step_dt


def update_action_rate(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, *,
  steps_per_iteration: int, initial_step: int, completed_iterations: int,
) -> None:
  del env_ids
  iteration = completed_iterations + max(env.common_step_counter - initial_step, 0) / steps_per_iteration
  weight = -0.1 - 0.3 * min(iteration / 1000, 1.0)
  env.reward_manager.get_term_cfg("action_rate").weight = weight
  env.extras.setdefault("log", {})["Curriculum/action_rate_weight"] = weight
