"""Flat-ground MuJoCo Warp recovery environment for RIG Arm."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import CollisionCfg
from mjlab.viewer import ViewerConfig

from src.assets.robots.rig_arm.rig_arm_constants import RIG_ARM_JOINTS, get_rig_arm_robot_cfg

from . import mdp as recovery

_ROBOT = SceneEntityCfg(
  "robot", joint_names=RIG_ARM_JOINTS, actuator_names=RIG_ARM_JOINTS, preserve_order=True,
)


def _observations() -> ObservationGroupCfg:
  return ObservationGroupCfg(concatenate_terms=True, terms={
    "joint_angles": ObservationTermCfg(func=recovery.joint_angles, params={"asset_cfg": _ROBOT}),
    "imu_gravity": ObservationTermCfg(
      func=mdp.projected_gravity_from_sensor, params={"sensor_name": recovery.IMU_GRAVITY_SENSOR},
    ),
    "imu_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": recovery.IMU_GYRO_SENSOR},
    ),
    "screen_pose": ObservationTermCfg(
      func=recovery.screen_pose,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=("screen_center", "imu"), preserve_order=True),
        "enabled": False,
      },
    ),
    "last_action": ObservationTermCfg(func=mdp.last_action),
  })


def rig_arm_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="geom", pattern=r".*_collision", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="foundation", entity="robot"),
      fields=("found",), reduce="none", num_slots=1,
    ),
    ContactSensorCfg(
      name="non_root_ground",
      primary=ContactMatch(
        mode="geom", pattern=r".*_collision", entity="robot", exclude=("foundation_collision",),
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",), reduce="none", num_slots=1,
    ),
  )
  events = {
    "random_drop": EventTermCfg(
      func=recovery.reset_drop, mode="reset", params={"clearance": 0.10, "joint_noise": 0.60},
    ),
  }
  if not play:
    events[recovery.ACTION_RATE_SCHEDULE] = EventTermCfg(
      func=recovery.update_action_rate, mode="step",
      params={"steps_per_iteration": 48, "initial_step": 0, "completed_iterations": 0},
    )
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=1 if play else 2048,
      entities={"robot": get_rig_arm_robot_cfg()},
      terrain=TerrainEntityCfg(terrain_type="plane", collisions=(CollisionCfg(
        geom_names_expr=("terrain",), contype=2, conaffinity=1, condim=3, priority=1,
      ),)),
      sensors=sensors,
    ),
    sim=SimulationCfg(
      nconmax=96, njmax=384, contact_sensor_maxmatch=64,
      mujoco=MujocoCfg(timestep=0.002, integrator="implicitfast", ccd_iterations=50),
    ),
    decimation=10,
    episode_length_s=6.0,
    viewer=ViewerConfig(body_name="foundation", lookat=(0.0, 0.0, 0.15), distance=0.7, elevation=-15.0),
    observations={"actor": _observations(), "critic": _observations()},
    actions={"joint_pos": recovery.PassiveJointPositionActionCfg(
      entity_name="robot", actuator_names=RIG_ARM_JOINTS, preserve_order=True,
      scale=1.0, use_default_offset=False,
    )},
    events=events,
    rewards={
      "home_pose": RewardTermCfg(
        func=recovery.home_pose, weight=1.0, params={"asset_cfg": _ROBOT, "std": 0.25},
      ),
      "imu_upright": RewardTermCfg(func=recovery.imu_upright, weight=1.0),
      "self_collision": RewardTermCfg(
        func=recovery.contact_cost, weight=-1.0, params={"sensor_name": "self_collision"},
      ),
      "non_root_ground": RewardTermCfg(
        func=recovery.contact_cost, weight=-1.0, params={"sensor_name": "non_root_ground"},
      ),
      "joint_vel": RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.02, params={"asset_cfg": _ROBOT}),
      "joint_acc": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": _ROBOT}),
      "joint_torques": RewardTermCfg(func=mdp.joint_torques_l2, weight=-0.01, params={"asset_cfg": _ROBOT}),
      "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0, params={"asset_cfg": _ROBOT}),
      "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.4 if play else -0.1),
      "success_bonus": RewardTermCfg(
        func=recovery.terminal_reward, weight=10.0, params={"term_name": "success"},
      ),
      "deadline_penalty": RewardTermCfg(
        func=recovery.terminal_reward, weight=-2.0, params={"term_name": "deadline"},
      ),
    },
    terminations={
      "success": TerminationTermCfg(
        func=recovery.HoldHomePose, params={"asset_cfg": _ROBOT, "tolerance": math.radians(5.0), "hold_s": 1.0},
      ),
      "deadline": TerminationTermCfg(func=recovery.deadline),
    },
  )


def rig_arm_repeated_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = rig_arm_recovery_env_cfg(play=play)
  cfg.episode_length_s = 30.0
  cfg.events["random_drop"].params["joint_noise"] = None
  success = cfg.terminations.pop("success")
  cfg.terminations["deadline"] = TerminationTermCfg(func=mdp.time_out)
  cfg.rewards["success_bonus"] = RewardTermCfg(
    func=recovery.RepeatedRecoveryBonus, weight=cfg.rewards["success_bonus"].weight,
    params=success.params,
  )
  cfg.events["tip_after_recovery"] = EventTermCfg(
    func=recovery.TipAfterRecovery, mode="step",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("neck",)),
      "torque_nm": 1.5,
      "upward_force_n": 2.0,
      "duration_s": 0.020,
    },
  )
  return cfg
