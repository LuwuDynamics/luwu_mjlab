"""Flat Ranger locomotion and recovery in one six-action policy."""
import copy
import math
from dataclasses import dataclass, fields
from typing import Literal
import mujoco
from mjlab.sim import MujocoCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.spec_config import CollisionCfg
from mjlab.envs import mdp as common_mdp
from mjlab.envs.mdp import dr
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from src.assets.robots.xgoranger.xgoranger_constants import LEG_JOINTS, WHEEL_JOINTS
from src.assets.robots.xgoranger.xgoranger_locomotion_constants import get_xgoranger_locomotion_robot_cfg
from .commands import RangerMotionCommandCfg
from . import mdp


@dataclass
class RangerMujocoCfg(MujocoCfg):
    """Use Warp's RK4 integrator for large angular impulses."""
    integrator: Literal['rk4'] = 'rk4'

    def apply(self, model):
        values = {field.name: getattr(self, field.name) for field in fields(MujocoCfg)}
        values['integrator'] = 'implicitfast'
        MujocoCfg(**values).apply(model)
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4


def xgoranger_locomotion_env_cfg(play=False):
    cfg = make_velocity_env_cfg()
    options = {field.name: getattr(cfg.sim.mujoco, field.name) for field in fields(MujocoCfg)}
    options.pop('integrator')
    cfg.sim.mujoco = RangerMujocoCfg(**options)
    cfg.scene.num_envs = 1 if play else 2048
    cfg.scene.entities = {'robot': get_xgoranger_locomotion_robot_cfg()}
    cfg.sim.mujoco.timestep = .001
    cfg.sim.nconmax = 128
    cfg.sim.njmax = 2000
    cfg.decimation = 20
    cfg.episode_length_s = 30.
    cfg.scene.terrain.terrain_type = 'plane'
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.terrain.collisions = (CollisionCfg(geom_names_expr=('terrain',), contype=2, conaffinity=1, condim=3, priority=1),)
    sensors = []
    for name, bodies in [('wheel_ground', ('R_wheel', 'L_wheel')),
                         ('head_ground', ('base_link',)),
                         ('nonwheel_ground', ('base_link', 'R_shoulder', 'L_shoulder', 'R_leg', 'L_leg'))]:
        sensors.append(ContactSensorCfg(name=name,
            primary=ContactMatch(mode='body', pattern=bodies, entity='robot'),
            secondary=ContactMatch(mode='body', pattern='terrain'), fields=('found',), reduce='none', num_slots=1))
    cfg.scene.sensors = tuple(sensors)
    legs = SceneEntityCfg('robot', joint_names=LEG_JOINTS, preserve_order=True)
    wheels = SceneEntityCfg('robot', joint_names=WHEEL_JOINTS, preserve_order=True)
    all_joints = SceneEntityCfg('robot', joint_names=LEG_JOINTS+WHEEL_JOINTS, preserve_order=True)
    cfg.actions = {
        'leg_position': mdp.LimitedLegActionCfg(entity_name='robot', actuator_names=LEG_JOINTS,
                                               preserve_order=True, scale=.25, use_default_offset=True),
        'wheel_torque': mdp.WheelTorqueActionCfg(entity_name='robot', actuator_names=WHEEL_JOINTS,
                                                preserve_order=True, scale=.12),
    }
    cfg.commands = {'motion': RangerMotionCommandCfg(resampling_time_range=(4., 8.), play=play)}
    terms = {
        'ang_vel': ObservationTermCfg(func=mdp.angular_velocity, noise=UniformNoiseCfg(n_min=-.2, n_max=.2)),
        'gravity': ObservationTermCfg(func=mdp.gravity, noise=UniformNoiseCfg(n_min=-.05, n_max=.05)),
        'commands': ObservationTermCfg(func=mdp.motion_command),
        'height': ObservationTermCfg(func=mdp.base_height, noise=UniformNoiseCfg(n_min=-.005, n_max=.005)),
        'joint_pos': ObservationTermCfg(func=mdp.leg_position, params={'asset_cfg': legs},
                                       noise=UniformNoiseCfg(n_min=-.03, n_max=.03)),
        'joint_vel': ObservationTermCfg(func=mdp.joint_velocity, params={'asset_cfg': all_joints},
                                       noise=UniformNoiseCfg(n_min=-.5, n_max=.5)),
        'last_action': ObservationTermCfg(func=mdp.last_action),
    }
    critic = copy.deepcopy(terms)
    critic['lin_vel'] = ObservationTermCfg(func=mdp.linear_velocity)
    cfg.observations = {
        'actor': ObservationGroupCfg(terms=terms, enable_corruption=not play),
        'critic': ObservationGroupCfg(terms=critic, enable_corruption=False),
    }
    cfg.rewards = {
        'track_pitch': RewardTermCfg(func=mdp.tracking, weight=8., params={'kind': 'pitch', 'std': math.radians(15.)}),
        'track_roll': RewardTermCfg(func=mdp.tracking, weight=1., params={'kind': 'roll', 'std': math.radians(10.)}),
        'track_height': RewardTermCfg(func=mdp.tracking, weight=1., params={'kind': 'height', 'std': .025}),
        'track_vx': RewardTermCfg(func=mdp.tracking, weight=3., params={'kind': 'vx', 'std': .25}),
        'track_yaw': RewardTermCfg(func=mdp.tracking, weight=2., params={'kind': 'yaw', 'std': .75}),
        'nonwheel_contact': RewardTermCfg(func=mdp.nonwheel_contact, weight=-3.),
        'head_contact': RewardTermCfg(func=mdp.head_contact, weight=-5.),
        'home_pose': RewardTermCfg(func=mdp.home_pose, weight=.25, params={'asset_cfg': legs}),
        'joint_vel': RewardTermCfg(func=common_mdp.joint_vel_l2, weight=-.01, params={'asset_cfg': legs}),
        'joint_acc': RewardTermCfg(func=common_mdp.joint_acc_l2, weight=-2.5e-7, params={'asset_cfg': legs}),
        'joint_limits': RewardTermCfg(func=common_mdp.joint_pos_limits, weight=-10., params={'asset_cfg': legs}),
        'action_rate_l2': RewardTermCfg(func=common_mdp.action_rate_l2, weight=-.1),
        'wheel_overspeed': RewardTermCfg(func=mdp.wheel_overspeed, weight=-.01, params={'asset_cfg': wheels}),
    }
    cfg.terminations = {'time_out': TerminationTermCfg(func=common_mdp.time_out, time_out=True)}
    cfg.events = {'reset_nominal': EventTermCfg(func=mdp.reset_nominal, mode='reset')}
    if not play:
        cfg.events['friction'] = EventTermCfg(func=dr.geom_friction, mode='reset', params={
            'asset_cfg': SceneEntityCfg('terrain', geom_names=('terrain',)), 'ranges': (.1, 1.),
            'distribution': 'uniform', 'operation': 'abs', 'axes': [0], 'shared_random': True})
        cfg.events['push'] = EventTermCfg(func=mdp.scheduled_push, mode='step')
    cfg.curriculum.clear()
    cfg.metrics.clear()
    cfg.viewer.body_name = 'base_link'
    cfg.viewer.distance = 1.
    cfg.viewer.elevation = 20.
    return cfg
