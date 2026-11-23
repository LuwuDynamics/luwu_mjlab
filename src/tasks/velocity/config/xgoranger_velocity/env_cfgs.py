"""Flat velocity task with inertial DR, timed pushes and contact reset."""
from dataclasses import dataclass, fields, replace
import math
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sim import MujocoCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.event_manager import EventTermCfg
from src.assets.robots.xgoranger.xgoranger_constants import WHEEL_JOINTS
from src.tasks.velocity.config.xgoranger.env_cfgs import xgoranger_locomotion_env_cfg
from .commands import VelocityCommandCfg
from . import mdp


@dataclass(kw_only=True)
class RangerVelocityEnvCfg(ManagerBasedRlEnvCfg):
    posture_rewards_enabled: bool = True


def xgoranger_velocity_env_cfg(play=False):
    base = xgoranger_locomotion_env_cfg(play=play)
    cfg = RangerVelocityEnvCfg(**{f.name: getattr(base, f.name)
                                for f in fields(ManagerBasedRlEnvCfg) if f.init})
    if not play:
        cfg.scene.num_envs = 4096
    # There are no large externally applied torques in this simpler task.
    values = {f.name: getattr(cfg.sim.mujoco, f.name) for f in fields(MujocoCfg)}
    values.update(timestep=.002, integrator='implicitfast')
    cfg.sim.mujoco = MujocoCfg(**values)
    cfg.decimation = 10
    articulation = cfg.scene.entities['robot'].articulation
    leg_actuator, wheel_actuator = articulation.actuators
    articulation.actuators = (
        leg_actuator,
        replace(wheel_actuator, delay_min_lag=leg_actuator.delay_min_lag,
                delay_max_lag=leg_actuator.delay_max_lag),
    )
    cfg.actions['wheel_torque'] = mdp.WheelTorqueActionCfg(
        entity_name='robot', actuator_names=WHEEL_JOINTS, preserve_order=True, scale=mdp.WHEEL_TORQUE_LIMIT)
    cfg.commands = {'motion': VelocityCommandCfg(resampling_time_range=(4.,8.), play=play)}
    noise_limits = {'ang_vel': 0.15, 'gravity': 0.03}
    for group in cfg.observations.values():
        terms = {}
        for name, term in group.terms.items():
            if name == 'commands':
                terms[name] = ObservationTermCfg(func=mdp.command)
                terms['reserved_commands'] = ObservationTermCfg(func=mdp.reserved_command_slots)
            elif name in noise_limits:
                limit = noise_limits[name]
                terms[name] = replace(term, noise=replace(term.noise, n_min=-limit, n_max=limit))
            else:
                terms[name] = term
        group.terms = terms
    for name in ['track_pitch', 'track_roll', 'track_height', 'nonwheel_contact', 'head_contact']:
        cfg.rewards.pop(name)
    cfg.rewards['home_pose'].weight = 1.
    cfg.rewards['home_pose'].func = mdp.home_pose
    cfg.rewards['home_pose'].params['std'] = math.radians(10.)
    cfg.rewards['track_vx'].weight = 6.
    cfg.rewards['track_vx'].params['std'] = .20
    cfg.rewards['track_yaw'].params['std'] = .50
    cfg.rewards['lin_vel_z_l2'] = RewardTermCfg(func=mdp.base_vertical_velocity_l2, weight=-1.0)
    cfg.rewards['ang_vel_xy_l2'] = RewardTermCfg(func=mdp.base_tilt_angular_velocity_l2, weight=-0.10)
    cfg.rewards['action_rate_l2'] = RewardTermCfg(func=mdp.leg_action_rate_l2, weight=-0.6)
    cfg.rewards['wheel_action_rate'] = RewardTermCfg(func=mdp.wheel_action_rate_l2, weight=-0.15)
    cfg.rewards['action_target_l2'] = RewardTermCfg(func=mdp.action_target_l2, weight=-.03)
    cfg.rewards['wheel_x_alignment'] = RewardTermCfg(
        func=mdp.wheel_x_misalignment, weight=-50.0,
        params={'asset_cfg': SceneEntityCfg('robot', body_names=('R_wheel', 'L_wheel'),
                                            preserve_order=True)})
    for name, kind, weight, std in [
        ('track_pitch', 'pitch', 1., math.radians(15.)),
        ('track_roll', 'roll', .5, math.radians(10.)),
        ('track_height', 'height', .5, .025),
    ]:
        cfg.rewards[name] = RewardTermCfg(func=mdp.posture_tracking, weight=weight,
                                        params={'kind': kind, 'std': std})
    cfg.rewards['alive'] = RewardTermCfg(func=mdp.alive, weight=.5)
    cfg.rewards['failure'] = RewardTermCfg(func=mdp.termination_penalty, weight=-10.)
    cfg.events['reset_nominal'].func = mdp.reset_nominal
    cfg.events.pop('push', None)
    if not play:
        cfg.events['friction'].params['ranges'] = (0.3, 0.7)
        cfg.events['mass_com'] = EventTermCfg(
            func=mdp.randomize_mass_com, mode='reset', params={
                'asset_cfg': SceneEntityCfg('robot', body_names=('.*',), preserve_order=True),
                'base_cfg': SceneEntityCfg('robot', body_names=('base_link',)),
                'mass_scale_range': (.95, 1.05), 'com_half_ranges': (.003, .003, .003)})
        cfg.events['push'] = EventTermCfg(func=mdp.schedule_push, mode='step', params={
            'start_iteration': 1500, 'interval_s': 8., 'duration_s': .02, 'speed_range': (.2, 1.)})
    cfg.terminations = {
        'nonwheel_contact': TerminationTermCfg(func=mdp.nonwheel_contact),
        'time_out': TerminationTermCfg(func=mdp.time_out, time_out=True),
    }
    return cfg
