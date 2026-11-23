"""Standing recovery I/O with active motors and direction-specific roll rewards."""

from mjlab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from src.assets.robots.xgoranger.xgoranger_constants import LEG_JOINTS, WHEEL_JOINTS
from src.tasks.recovery.xgoranger import mdp as recovery
from src.tasks.recovery.xgoranger_standing.env_cfgs import xgoranger_standing_recovery_env_cfg
from src.tasks.velocity.config.xgoranger import mdp as locomotion
from src.tasks.velocity.config.xgoranger_velocity import mdp as velocity

from . import mdp


def xgoranger_roll_env_cfg(*, direction, play=False):
    cfg = xgoranger_standing_recovery_env_cfg(play=play)
    cfg.episode_length_s = 5.0
    cfg.actions["leg_position"] = locomotion.LimitedLegActionCfg(
        entity_name="robot", actuator_names=LEG_JOINTS, preserve_order=True,
        scale=cfg.actions["leg_position"].scale, use_default_offset=True,
    )
    cfg.actions["wheel_torque"] = velocity.WheelTorqueActionCfg(
        entity_name="robot", actuator_names=WHEEL_JOINTS, preserve_order=True,
        scale=cfg.actions["wheel_torque"].scale,
    )
    cfg.events.pop("random_drop")
    cfg.events["reset_roll"] = EventTermCfg(
        func=mdp.reset_roll, mode="reset", params={
            "direction": direction,
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True),
            "play": play,
        },
    )
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)
    cfg.rewards["joint_vel"].weight = -0.003
    cfg.rewards["joint_limits"].weight = -3.0
    cfg.rewards = {
        "max_roll_angle": RewardTermCfg(func=mdp.max_roll_angle, weight=0.15),
        "roll_direction": RewardTermCfg(func=mdp.roll_direction, weight=6.0),
        "landing_ground_contact": RewardTermCfg(func=mdp.landing_ground_contact, weight=-1.0),
        "xy_drift": RewardTermCfg(func=mdp.xy_drift, weight=-1.0),
        "leg_symmetry": RewardTermCfg(func=mdp.leg_symmetry, weight=0.1, params={"asset_cfg": legs}),
        "landing": RewardTermCfg(func=mdp.landing, weight=4.0, params={"asset_cfg": legs}),
        "pitch_overspeed": RewardTermCfg(func=mdp.pitch_overspeed, weight=-0.1),
        "off_axis_rotation": RewardTermCfg(func=mdp.off_axis_rotation, weight=-0.05),
        "joint_vel": cfg.rewards["joint_vel"],
        "joint_acc": cfg.rewards["joint_acc"],
        "joint_limits": cfg.rewards["joint_limits"],
        "wheel_overspeed": cfg.rewards["wheel_overspeed"],
        "action_rate_l2": RewardTermCfg(func=velocity.leg_action_rate_l2, weight=-0.1),
        "wheel_action_rate": RewardTermCfg(func=velocity.wheel_action_rate_l2, weight=-0.1),
        "action_target_l2": RewardTermCfg(func=velocity.action_target_l2, weight=-0.01),
        "success_bonus": RewardTermCfg(func=recovery.recovery_success_bonus, weight=30.0),
        "deadline_penalty": RewardTermCfg(func=recovery.recovery_deadline_penalty, weight=-5.0),
    }
    cfg.terminations = {
        "success": TerminationTermCfg(
            func=mdp.roll_success, params={"direction": direction, "asset_cfg": legs},
        ),
        "xy_limit_failure": TerminationTermCfg(func=mdp.xy_limit_failure),
        "deadline_failure": TerminationTermCfg(func=mdp.deadline_failure),
    }
    return cfg
