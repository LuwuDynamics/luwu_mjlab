"""Native mjlab fall-recovery task for RIG TARS."""

import math
from pathlib import Path

import mujoco
import torch
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz
from mjlab.viewer import ViewerConfig

from src.tasks.flat_ground import SlewPositionAction, SlewPositionActionCfg, flat_simulation, load_robot_spec, observation_group

_JOINTS = ("hip_l", "hip_r", "lift")
_SCALE = (2.4, 2.4, 0.014)
_STAND_HEIGHT = 0.0728
_TARS = SceneEntityCfg(
  "robot", joint_names=_JOINTS, actuator_names=("a_hip_l", "a_hip_r", "a_lift"), preserve_order=True,
)


def _spec() -> mujoco.MjSpec:
  return load_robot_spec(Path(__file__).with_name("models") / "tars.xml")


def _action(env: ManagerBasedRlEnv) -> SlewPositionAction:
  term = env.action_manager.get_term("joint_pos")
  assert isinstance(term, SlewPositionAction)
  return term


def _reset_fall(env: ManagerBasedRlEnv, env_ids: torch.Tensor, play: bool) -> None:
  robot = env.scene["robot"]
  count = len(env_ids)
  root = robot.data.default_root_state[env_ids].clone()
  root[:, :3] += env.scene.env_origins[env_ids]
  zeros = root.new_zeros(count)
  pitch = zeros.new_full((count,), -math.pi / 2)
  yaw = zeros
  joints = robot.data.default_joint_pos[env_ids].clone()
  joint_ids, _ = robot.find_joints(_JOINTS, preserve_order=True)
  hip = joints[:, joint_ids[:2]]
  lift = joints[:, joint_ids[2]]
  if not play:
    sign = torch.where(torch.rand(count, device=env.device) < 0.5, -1.0, 1.0)
    lean = torch.rand(count, device=env.device) < 1.0 / 3.0
    pitch = sign * torch.where(
      lean, zeros.new_empty(count).uniform_(math.radians(25), math.radians(70)), math.pi / 2,
    )
    yaw = zeros.new_empty(count).uniform_(-math.pi, math.pi)
    hip = hip.uniform_(-1.2, 1.2) * (torch.rand_like(hip) < 0.7)
    lift = lift.uniform_(-0.01, 0.01)
    joints[:, joint_ids[:2]] = hip
    joints[:, joint_ids[2]] = lift

  # Set the root above the support of the three collision boxes at the sampled pose.
  # Each arm rotates around local -Y, and the slider shifts along local +Z.
  arm_pitch = pitch[:, None] - hip
  torso_support = 0.01971 * pitch.sin().abs() + 0.07221 * pitch.cos().abs()
  arm_support = (
    0.0211 * arm_pitch.sin().abs() + 0.0726 * arm_pitch.cos().abs()
    - lift[:, None] * pitch.cos()[:, None]
  ).amax(dim=1)
  root[:, 2] = env.scene.env_origins[env_ids, 2] + torch.maximum(torso_support, arm_support) + 0.001
  root[:, 3:7] = quat_from_euler_xyz(zeros, pitch, yaw)
  robot.write_root_state_to_sim(root, env_ids=env_ids)
  robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids)


def _clock(env: ManagerBasedRlEnv) -> torch.Tensor:
  time = (env.episode_length_buf * env.step_dt / 10.0).clamp(max=1.5)
  return torch.cat((time[:, None], time.new_zeros((env.num_envs, 3))), dim=1)


def _frame(env: ManagerBasedRlEnv) -> torch.Tensor:
  data = env.scene["robot"].data
  action = _action(env)
  gyro = data.root_link_ang_vel_b.clamp(-17.45, 17.45)
  return torch.cat((
    data.projected_gravity_b,
    0.25 * gyro,
    action.applied / action.scales,
    action.raw_action.clamp(-1.0, 1.0),
  ), dim=1)


def _privileged(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  data = env.scene[asset_cfg.name].data
  return torch.cat((
    data.joint_pos[:, asset_cfg.joint_ids] / _action(env).scales,
    data.joint_vel[:, asset_cfg.joint_ids] * 0.1,
    data.root_link_lin_vel_b,
    data.root_link_ang_vel_b,
    height(env)[:, None] / _STAND_HEIGHT,
  ), dim=1)


def height(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


class _Standing(ManagerTermBase):
  """Detect a full second of stable standing in each independent world."""

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self.duration = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids=None) -> None:
    self.duration[env_ids] = 0.0

  def __call__(self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    hip_l, hip_r, lift = data.joint_pos[:, asset_cfg.joint_ids].abs().unbind(dim=1)
    stable = (
      (data.projected_gravity_b[:, 2] < -0.97)
      & (height(env) > 0.066)
      & (data.root_link_ang_vel_b.square().sum(dim=1) < 0.6**2)
      & (hip_l < 0.35) & (hip_r < 0.35) & (lift < 0.012)
    )
    self.duration.copy_(torch.where(stable, self.duration + env.step_dt, 0.0))
    return self.duration >= 1.0


class _GetupProgress(ManagerTermBase):
  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self.previous = torch.full((env.num_envs,), torch.nan, device=env.device)

  def reset(self, env_ids=None) -> None:
    self.previous[env_ids] = torch.nan

  def __call__(self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    hip_l, hip_r, lift = data.joint_pos[:, asset_cfg.joint_ids].abs().unbind(dim=1)
    up = (-data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
    stand_height = (height(env) / _STAND_HEIGHT).clamp(0.0, 1.0)
    home = torch.exp(-(hip_l + hip_r) / 0.8 - lift / 0.01)
    potential = 10.0 * up + 5.0 * stand_height + 8.0 * up.square() * home
    progress = torch.where(self.previous.isnan(), 0.0, potential - self.previous)
    self.previous.copy_(potential)
    return progress


def _servo_cost(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  data = env.scene[asset_cfg.name].data
  hip_speed = data.joint_vel[:, asset_cfg.joint_ids[:2]].abs()
  above_limit = (hip_speed - 7.5).clamp(min=0.0).square().sum(dim=1)
  rate = (env.action_manager.action.clamp(-1.0, 1.0)
          - env.action_manager.prev_action.clamp(-1.0, 1.0)).square().sum(dim=1)
  angular = data.root_link_ang_vel_b.square().sum(dim=1)
  outside_limits = (env.action_manager.action.abs() - 1.0).clamp(min=0.0).square().sum(dim=1)
  force = data.actuator_force[:, asset_cfg.actuator_ids]
  limits = force.new_tensor((0.2256, 0.2256, 8.81094))
  effort = (force / limits).square().sum(dim=1)
  return 0.05 + 0.01 * angular + 0.02 * rate + 0.15 * above_limit + 0.3 * outside_limits + 0.05 * effort


def _success(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.termination_manager.get_term("standing").float()


def tars_getup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  robot = EntityCfg(
    spec_fn=_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, _STAND_HEIGHT), joint_pos={".*": 0.0}, joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(actuators=(
      XmlActuatorCfg(target_names_expr=_JOINTS, delay_min_lag=8 if play else 0,
                     delay_max_lag=8 if play else 12),
    )),
  )
  events = {
    "fall": EventTermCfg(func=_reset_fall, mode="reset", params={"play": play}),
  }
  if not play:
    events.update({
      "servo_gains": EventTermCfg(
        func=mdp.dr.pd_gains, mode="reset",
        params={"kp_range": (0.8, 1.25), "kd_range": (0.85, 1.15)},
      ),
      "servo_effort": EventTermCfg(
        func=mdp.dr.effort_limits, mode="reset", params={"effort_limit_range": (0.8, 1.42)},
      ),
      "inertia": EventTermCfg(
        func=mdp.dr.pseudo_inertia, mode="reset", params={"alpha_range": (0.9, 1.1)},
      ),
      "floor_friction": EventTermCfg(
        func=mdp.dr.geom_friction, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", geom_names=("torso_box", "arm_l_box", "arm_r_box")),
                "ranges": (0.65, 1.35), "operation": "scale", "shared_random": True},
      ),
    })
  def observation_terms() -> dict[str, ObservationTermCfg]:
    return {
      "clock": ObservationTermCfg(func=_clock),
      "servo_history": ObservationTermCfg(func=_frame, history_length=2, flatten_history_dim=True),
    }
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(num_envs=1 if play else 4096, entities={"robot": robot}),
    sim=flat_simulation(0.002),
    decimation=50,
    episode_length_s=12.0,
    scale_rewards_by_dt=False,
    viewer=ViewerConfig(lookat=(0.0, 0.0, 0.07), distance=0.45, azimuth=110.0, elevation=-18.0),
    observations={
      "actor": observation_group(**observation_terms()),
      "critic": observation_group(
        **observation_terms(), state=ObservationTermCfg(func=_privileged, params={"asset_cfg": _TARS}),
      ),
    },
    actions={
      "joint_pos": SlewPositionActionCfg(
        entity_name="robot", joint_names=_JOINTS, scales=_SCALE, speed_limits=(8.0, 8.0, 0.25),
      ),
    },
    events=events,
    rewards={
      "progress": RewardTermCfg(func=_GetupProgress, weight=1.0, params={"asset_cfg": _TARS}),
      "servo_cost": RewardTermCfg(func=_servo_cost, weight=-1.0, params={"asset_cfg": _TARS}),
      "success": RewardTermCfg(func=_success, weight=30.0),
    },
    terminations={
      "standing": TerminationTermCfg(func=_Standing, params={"asset_cfg": _TARS}),
      "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    },
  )
