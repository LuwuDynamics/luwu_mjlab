"""Reuse the velocity robot and observations, recovering to standing after a drop."""
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from src.assets.robots.xgoranger.xgoranger_constants import LEG_JOINTS, WHEEL_JOINTS
from src.tasks.recovery.xgoranger import mdp as recovery
from src.tasks.velocity.config.xgoranger_velocity.env_cfgs import xgoranger_velocity_env_cfg
from .commands import ZeroVelocityCommandCfg
from . import mdp


def xgoranger_standing_recovery_env_cfg(play=False):
    cfg = xgoranger_velocity_env_cfg(play=play)
    cfg.episode_length_s = 7.
    cfg.scene.num_envs = 1 if play else 4096
    cfg.sim.mujoco.disableflags = ()
    cfg.actions['leg_position'] = recovery.PassiveDropJointPositionActionCfg(
        entity_name='robot', actuator_names=LEG_JOINTS, preserve_order=True,
        scale=.25, use_default_offset=True)
    cfg.actions['wheel_torque'] = mdp.PassiveWheelTorqueActionCfg(
        entity_name='robot', actuator_names=WHEEL_JOINTS, preserve_order=True, scale=.12)
    cfg.commands = {'motion': ZeroVelocityCommandCfg(resampling_time_range=(4., 8.), play=play)}
    cfg.events.pop('reset_nominal')
    cfg.events.pop('push', None)
    cfg.events['random_drop'] = EventTermCfg(func=mdp.reset_random_drop, mode='reset')
    legs = SceneEntityCfg('robot', joint_names=LEG_JOINTS, preserve_order=True)
    # Retain the established recovery shaping and add gated zero-speed tracking.
    cfg.rewards = {
        'upright': RewardTermCfg(func=recovery.upright, weight=2.5),
        'home_pose': RewardTermCfg(func=mdp.standing_pose, weight=6., params={'asset_cfg': legs, 'std': .125}),
        'nonwheel_contact': RewardTermCfg(func=mdp.nonwheel_contact_cost, weight=-3.),
        'hold_still': RewardTermCfg(func=recovery.hold_still, weight=-1., params={'asset_cfg': legs}),
        'track_vx': RewardTermCfg(func=mdp.zero_speed_tracking, weight=6., params={'kind': 'vx', 'std': .225}),
        'track_yaw': RewardTermCfg(func=mdp.zero_speed_tracking, weight=2., params={'kind': 'yaw', 'std': .375}),
        'joint_vel': cfg.rewards['joint_vel'],
        'joint_acc': cfg.rewards['joint_acc'],
        'joint_limits': cfg.rewards['joint_limits'],
        'wheel_overspeed': cfg.rewards['wheel_overspeed'],
        'action_rate_l2': RewardTermCfg(func=mdp.leg_action_rate_l2, weight=-.4),
        'wheel_action_rate': RewardTermCfg(func=mdp.wheel_action_rate_l2, weight=-.4),
        'action_target_l2': RewardTermCfg(func=mdp.action_target_l2, weight=-.1),
        'success_bonus': RewardTermCfg(func=recovery.recovery_success_bonus, weight=50.),
        'deadline_penalty': RewardTermCfg(func=recovery.recovery_deadline_penalty, weight=-10.),
    }
    cfg.rewards['joint_vel'].weight = -.02
    cfg.terminations = {
        'success': TerminationTermCfg(func=mdp.standing_success, params={
            'asset_cfg': legs, 'tilt_tolerance_deg': 10.,
            'joint_tolerance_deg': 10., 'hold_duration_s': 1.5}),
        'deadline_failure': TerminationTermCfg(func=recovery.deadline_failure),
    }
    return cfg
