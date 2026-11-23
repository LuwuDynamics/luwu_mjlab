"""P1 flat-ground locomotion and self-righting environments."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from src.assets.robots import get_p1_robot_cfg
from src.assets.robots.p1.p1_constants import (
  P1_BASE_BODY,
  P1_BODY_GEOMS,
  P1_FOOT_GEOMS,
  P1_FOOT_SITES,
  P1_JOINT_NAMES,
)
from src.tasks.velocity import mdp
from src.tasks.velocity.latency import apply_joint_feedback_delay, with_delayed_articulation
from src.tasks.velocity.mdp.actions import HeldJointPositionActionCfg
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_GAIT_PERIOD = 0.4
_ACTION_SCALE = 1.0
_FOOT_SENSOR = "feet_ground_contact"
_BODY_SENSOR = "nonfoot_ground_touch"
_LEG_JOINTS = r"^(fl|fr|rl|rr)_leg$"
_FINAL_ACTION_RATE_WEIGHT = -0.5
P1_ACTION_RATE_EVENT = "action_rate_weight"
P1_WALK_STAND_ANGLES = (0.2, 0.2, 0.0, 0.2, 0.2)


def _joint_angles(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return env.scene[asset_cfg.name].data.joint_pos_biased[:, asset_cfg.joint_ids]


def _forward_yaw_command(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return mdp.generated_commands(env, command_name)[:, (0, 2)]


def _walk_gait_phase(env: ManagerBasedRlEnv) -> torch.Tensor:
  # The observation manager queries term shapes before the reward manager exists.
  if hasattr(env, "reward_manager"):
    gait_reward = env.reward_manager.get_term_cfg("foot_gait")
  else:
    gait_reward = env.cfg.rewards["foot_gait"]
  cycles = env.episode_length_buf * env.step_dt / gait_reward.params["period"]
  angle = 2.0 * math.pi * cycles.remainder(1.0)
  return torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)


def _body_ground_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  return (env.scene[sensor_name].data.found > 0).flatten(start_dim=1).any(dim=1)


def _recovery_home_pose(
  env: ManagerBasedRlEnv,
  body_sensor_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  body_clear = ~_body_ground_contact(env, body_sensor_name)
  tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
  upright = (1.0 - tilt / (math.pi / 2.0)).clamp(0.0, 1.0)
  joint_ids = asset_cfg.joint_ids
  error = (robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]).abs()
  home_match = (1.0 - error / (math.pi / 2.0)).clamp(0.0, 1.0).mean(dim=1)
  return body_clear * upright * home_match


def _update_action_rate_weight(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  end_iteration: int,
  steps_per_iteration: int,
  step_offset: int,
) -> None:
  progress = min((env.common_step_counter + step_offset) / (end_iteration * steps_per_iteration), 1.0)
  weight = _FINAL_ACTION_RATE_WEIGHT * progress
  env.reward_manager.get_term_cfg("action_rate_l2").weight = weight
  env.extras.setdefault("log", {})["Curriculum/action_rate_weight"] = weight


def _stable_stand(
  env: ManagerBasedRlEnv,
  foot_sensor_name: str,
  body_sensor_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  min_upright = math.cos(math.radians(30.0))
  upright = ((-robot.data.projected_gravity_b[:, 2] - min_upright) / (1.0 - min_upright)).clamp(0.0, 1.0)
  feet = mdp.foot_contact(env, foot_sensor_name).flatten(start_dim=1).sum(dim=1)
  support = ((feet - 1.0) / 3.0).clamp(0.0, 1.0)
  body_clear = ~_body_ground_contact(env, body_sensor_name)
  linear_motion = torch.sum(robot.data.root_link_lin_vel_b.square(), dim=1) / 0.12**2
  angular_motion = torch.sum(robot.data.root_link_ang_vel_b.square(), dim=1) / 0.8**2
  return upright * body_clear * support * torch.exp(-linear_motion - angular_motion)


def _flat_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()
  cfg.sim.mujoco.timestep = 0.002
  cfg.sim.mujoco.integrator = "implicitfast"
  cfg.decimation = 10
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.nconmax = 64
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.scene.entities = {
    "robot": with_delayed_articulation(get_p1_robot_cfg(), play=play),
  }
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  ground = ContactMatch(mode="body", pattern="terrain")
  cfg.scene.sensors = (
    ContactSensorCfg(
      name=_FOOT_SENSOR,
      primary=ContactMatch(mode="geom", pattern=P1_FOOT_GEOMS, entity="robot"),
      secondary=ground,
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
    ),
    ContactSensorCfg(
      name=_BODY_SENSOR,
      primary=ContactMatch(mode="geom", pattern=P1_BODY_GEOMS, entity="robot"),
      secondary=ground,
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )
  actor = cfg.observations["actor"]
  actor.terms = {
    "joint_pos": replace(
      actor.terms["joint_pos"],
      func=_joint_angles,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=P1_JOINT_NAMES, preserve_order=True)},
    ),
    "projected_gravity": actor.terms["projected_gravity"],
    "base_ang_vel": actor.terms["base_ang_vel"],
    "actions": actor.terms["actions"],
    "command": ObservationTermCfg(func=_forward_yaw_command, params={"command_name": "twist"}),
  }
  critic = cfg.observations["critic"]
  critic.terms = {
    **actor.terms,
    **{name: critic.terms[name] for name in (
      "joint_vel", "base_lin_vel", "foot_height", "foot_air_time", "foot_contact", "foot_contact_forces",
    )},
  }
  critic.terms["foot_height"].params["asset_cfg"].site_names = P1_FOOT_SITES
  apply_joint_feedback_delay(cfg, play=play)

  cfg.viewer.body_name = P1_BASE_BODY
  cfg.viewer.distance = 0.45
  cfg.viewer.elevation = -10.0

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = P1_FOOT_GEOMS
  cfg.events["foot_friction"].params["ranges"] = (0.4, 1.2)
  cfg.events["base_com"].params["asset_cfg"].body_names = (P1_BASE_BODY,)
  cfg.events["base_com"].params["ranges"] = {axis: (-0.003, 0.003) for axis in range(3)}

  for reward in ("body_orientation_l2", "body_ang_vel"):
    cfg.rewards[reward].params["asset_cfg"].body_names = (P1_BASE_BODY,)
  cfg.rewards["pose"].params.update(
    std_standing={_LEG_JOINTS: 0.12, r"^waist$": 0.12},
    std_walking={_LEG_JOINTS: 0.35, r"^waist$": 0.25},
    std_running={_LEG_JOINTS: 0.50, r"^waist$": 0.35},
    walking_threshold=0.03,
    running_threshold=0.3,
  )
  cfg.rewards["action_rate_l2"].weight = -0.04
  cfg.rewards["nonfoot_contact"] = RewardTermCfg(
    func=mdp.illegal_contact,
    weight=-3.0,
    params={"sensor_name": _BODY_SENSOR, "force_threshold": 0.3},
  )

  twist = cfg.commands["twist"]
  assert isinstance(twist, mdp.UniformVelocityCommandCfg)
  twist.heading_command = False
  twist.rel_heading_envs = 0.0
  twist.ranges.heading = None
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.lock_joystick_ranges = True
  cfg.curriculum.clear()

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
  return cfg


def p1_flat_walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _flat_env_cfg(play)
  cfg.scene.entities["robot"].init_state.joint_pos = dict(
    zip(P1_JOINT_NAMES, P1_WALK_STAND_ANGLES, strict=True)
  )
  joint_action = cfg.actions["joint_pos"]
  assert isinstance(joint_action, JointPositionActionCfg)
  joint_action.actuator_names = P1_JOINT_NAMES
  joint_action.scale = _ACTION_SCALE
  joint_action.use_default_offset = False

  twist = cfg.commands["twist"]
  assert isinstance(twist, mdp.UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (0.0, 0.15)
  twist.ranges.ang_vel_z = (-0.45, 0.45)
  twist.deadband = 0.03

  for term, std in (("track_linear_velocity", 0.06), ("track_angular_velocity", 0.15)):
    cfg.rewards[term].weight = 4.0
    cfg.rewards[term].params["std"] = std
  cfg.rewards["foot_gait"].weight = 0.15
  # The sensor resolves feet in MJCF order, left/right front then left/right rear.
  cfg.rewards["foot_gait"].params.update(
    period=_GAIT_PERIOD, threshold=0.52, offset=[0.0, 0.5, 0.0, 0.5],
  )
  phase = ObservationTermCfg(func=_walk_gait_phase)
  cfg.observations["actor"].terms["phase"] = phase
  cfg.observations["critic"].terms["phase"] = phase
  for term in ("foot_gait", "foot_clearance", "foot_slip", "soft_landing", "stand_still"):
    cfg.rewards[term].params["command_threshold"] = twist.deadband
  for term in ("foot_clearance", "foot_slip"):
    cfg.rewards[term].params["asset_cfg"].site_names = P1_FOOT_SITES
    cfg.rewards[term].weight = -0.05
  cfg.rewards["foot_clearance"].params["target_height"] = 0.012
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": _BODY_SENSOR, "force_threshold": 2.0},
  )
  if play:
    cfg.episode_length_s = 1e9
  else:
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.25, 0.25),
    }
  return cfg


def p1_flat_turn_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _flat_env_cfg(play)
  cfg.episode_length_s = 6.0
  cfg.events.pop("push_robot", None)
  cfg.rewards["action_rate_l2"].weight = _FINAL_ACTION_RATE_WEIGHT if play else 0.0
  if not play:
    cfg.events[P1_ACTION_RATE_EVENT] = EventTermCfg(
      func=_update_action_rate_weight,
      mode="step",
      params={"end_iteration": 3000, "steps_per_iteration": 24, "step_offset": 0},
    )
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (0.03, 0.03),
    "roll": (-math.pi, math.pi), "pitch": (-math.pi, math.pi), "yaw": (-math.pi, math.pi),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.3, 0.3)
  cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.05, 0.05)
  cfg.actions["joint_pos"] = HeldJointPositionActionCfg(
    entity_name="robot",
    actuator_names=P1_JOINT_NAMES,
    scale=_ACTION_SCALE,
    use_default_offset=False,
    hold_duration_s=1.0,
    hold_reset_joint_pos=True,
  )

  twist = cfg.commands["twist"]
  assert isinstance(twist, mdp.UniformVelocityCommandCfg)
  twist.rel_standing_envs = 1.0
  twist.resampling_time_range = (10.0, 10.0)
  twist.ranges.lin_vel_x = (0.0, 0.0)
  twist.ranges.ang_vel_z = (0.0, 0.0)
  twist.debug_vis = False

  for term in (
    "track_linear_velocity", "track_angular_velocity", "foot_gait",
    "foot_clearance", "foot_slip", "soft_landing", "stand_still", "joint_pos_limits",
  ):
    del cfg.rewards[term]
  cfg.rewards["pose"] = RewardTermCfg(
    func=_recovery_home_pose,
    weight=4.0,
    params={
      "body_sensor_name": _BODY_SENSOR,
      "asset_cfg": SceneEntityCfg("robot", joint_names=P1_JOINT_NAMES, preserve_order=True),
    },
  )
  cfg.rewards["body_orientation_l2"].weight = -0.1
  cfg.rewards["body_ang_vel"].func = mdp.gravity_gated_body_ang_vel_penalty
  cfg.rewards["body_ang_vel"].weight = -0.03
  cfg.rewards["body_ang_vel"].params["gravity_z_threshold"] = 1.0
  cfg.rewards["angular_momentum"].func = mdp.gravity_gated_angular_momentum_penalty
  cfg.rewards["angular_momentum"].weight = -0.2
  cfg.rewards["angular_momentum"].params["gravity_z_threshold"] = -0.4
  cfg.rewards["joint_vel_l2"] = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.0025)
  cfg.rewards["recovery_progress"] = RewardTermCfg(
    func=mdp.recovery_progress,
    weight=5.0,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.rewards["stable_stand"] = RewardTermCfg(
    func=_stable_stand,
    weight=4.0,
    params={
      "foot_sensor_name": _FOOT_SENSOR,
      "body_sensor_name": _BODY_SENSOR,
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  cfg.rewards["nonfoot_contact"] = RewardTermCfg(
    func=_body_ground_contact,
    weight=-1.0,
    params={"sensor_name": _BODY_SENSOR},
  )
  del cfg.terminations["fell_over"]
  return cfg
