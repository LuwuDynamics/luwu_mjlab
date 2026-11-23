"""Pure wheel torque and immediate nonwheel-ground failure."""
from dataclasses import dataclass
import torch
from mjlab.envs.mdp.actions import JointEffortAction
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.managers.event_manager import requires_model_fields, RecomputeLevel
from mjlab.envs.mdp.dr._core import _get_entity_indices, _select_default_values
from src.tasks.velocity.config.xgoranger import mdp as locomotion
from src.assets.robots.xgoranger.xgoranger_locomotion_constants import NOMINAL_BASE_HEIGHT, WHEEL_TORQUE_LIMIT


class WheelTorqueAction(locomotion.WheelTorqueAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._ranger_env = env

    def process_actions(self, actions):
        # Scale the raw action, then enforce the shared wheel torque limit.
        JointEffortAction.process_actions(self, actions)
        self._processed_actions.clamp_(-WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT)

    def apply_actions(self):
        super().apply_actions()
        # Action application runs every physics substep, allowing push durations in physics substeps.
        apply_push_substep(self._ranger_env)


@dataclass(kw_only=True)
class WheelTorqueActionCfg(locomotion.WheelTorqueActionCfg):
    def build(self, env):
        return WheelTorqueAction(self, env)


def command(env):
    return env.command_manager.get_command('motion')


def reserved_command_slots(env):
    # Preserve the explicitly requested 28-input network and observation layout.
    # These three constant zeros are padding, not height/pitch/roll commands.
    return env.action_manager.action.new_zeros((env.num_envs, 3))


def nonwheel_contact(env):
    return locomotion.contact(env, 'nonwheel_ground')


def time_out(env):
    return (env.episode_length_buf >= env.max_episode_length) & ~nonwheel_contact(env)


def termination_penalty(env):
    # Actual one-shot penalty equals the configured weight.
    return nonwheel_contact(env).float() / env.step_dt


def alive(env):
    return (~nonwheel_contact(env)).float()


def home_pose(env, asset_cfg, std):
    """Track the four default leg angles with an explicit angular scale."""
    error = locomotion.leg_position(env, asset_cfg)
    return torch.exp(-error.square().mean(dim=1)/std**2)


def leg_action_rate_l2(env):
    """Squared raw action change for four leg positions, followed by two wheels."""
    delta = env.action_manager.action[:, :4] - env.action_manager.prev_action[:, :4]
    return delta.square().sum(dim=1)


def wheel_action_rate_l2(env):
    """Squared raw action change for the two wheel torque commands."""
    delta = env.action_manager.action[:, 4:6] - env.action_manager.prev_action[:, 4:6]
    return delta.square().sum(dim=1)


def action_target_l2(env):
    """Penalize all six raw targets before position/torque scaling and clipping."""
    return env.action_manager.action.square().sum(dim=1)


def base_vertical_velocity_l2(env):
    """Penalize base-frame vertical motion using the physical state."""
    return locomotion.linear_velocity(env)[:, 2].square()


def base_tilt_angular_velocity_l2(env):
    """Penalize body roll/pitch angular velocity; exclude commanded yaw."""
    return locomotion.angular_velocity(env)[:, :2].square().sum(dim=1)


def wheel_x_misalignment(env, asset_cfg):
    """Absolute wheel-axis fore/aft offset in metres, measured in the base frame."""
    robot = env.scene[asset_cfg.name]
    positions = robot.data.body_link_pos_w[:, asset_cfg.body_ids]
    delta_w = positions[:, 0] - positions[:, 1]
    delta_x_b = quat_apply_inverse(robot.data.root_link_quat_w, delta_w)[:, 0]
    return delta_x_b.abs()


def posture_speed_factor(env):
    """Full posture weight at low commanded speed; half weight at high speed."""
    target = command(env)
    speed = target[:, 0].abs() + (target[:, 1]/4.).abs()
    return 1. - .5 * ((speed-.1)/.2).clamp(0., 1.)


def posture_tracking(env, kind, std):
    """Posture rewards for fixed targets; no posture command inputs."""
    if not env.cfg.posture_rewards_enabled:
        return env.action_manager.action.new_zeros(env.num_envs)
    if kind == 'height':
        error = locomotion.base_height(env)[:, 0] - NOMINAL_BASE_HEIGHT
    else:
        roll, pitch = locomotion.body_angles(env)
        error = pitch if kind == 'pitch' else roll
        error = torch.atan2(error.sin(), error.cos())
    return torch.exp(-error.square()/std**2) * posture_speed_factor(env)


@requires_model_fields('body_mass', 'body_inertia', 'body_ipos', recompute=RecomputeLevel.set_const)
def randomize_mass_com(env, env_ids, asset_cfg, base_cfg, mass_scale_range, com_half_ranges):
    """Uniform density scaling and a specified whole-robot COM displacement."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
    robot = env.scene[asset_cfg.name]
    bodies = _get_entity_indices(robot.indexing, asset_cfg, 'body', False)
    env_ids = env_ids.to(dtype=bodies.dtype)
    base = _get_entity_indices(robot.indexing, base_cfg, 'body', False)
    masses = _select_default_values(env, 'body_mass', env_ids, bodies)
    inertia = _select_default_values(env, 'body_inertia', env_ids, bodies)
    base_mass = _select_default_values(env, 'body_mass', env_ids, base)[:, 0]
    base_ipos = _select_default_values(env, 'body_ipos', env_ids, base)[:, 0]
    scale = torch.empty(len(env_ids), 1, device=env.device).uniform_(*mass_scale_range)
    shift = (torch.rand(len(env_ids), 3, device=env.device)*2.-1.) * masses.new_tensor(com_half_ranges)
    rows, cols = torch.meshgrid(env_ids, bodies, indexing='ij')
    env.sim.model.body_mass[rows, cols] = masses*scale
    env.sim.model.body_inertia[rows, cols] = inertia*scale[..., None]
    # Offset the chassis COM enough to obtain the requested entire-robot shift.
    ratio = masses.sum(dim=1)/base_mass
    env.sim.model.body_ipos[env_ids, base[0]] = base_ipos + shift*ratio[:, None]
    if not hasattr(env, '_ranger_sampled_com_shift'):
        env._ranger_sampled_com_shift = torch.zeros(env.num_envs, 3, device=env.device)
        env._ranger_sampled_mass_scale = torch.ones(env.num_envs, device=env.device)
    env._ranger_sampled_com_shift[env_ids] = shift
    env._ranger_sampled_mass_scale[env_ids] = scale[:, 0]


def _push_state(env):
    if not hasattr(env, '_ranger_push'):
        robot = env.scene['robot']
        env._ranger_push = {
            'base_ids': robot.find_bodies('base_link')[0],
            'robot_ids': robot.indexing.body_ids,
            'next_step': torch.full((env.num_envs,), round(8./env.step_dt), device=env.device, dtype=torch.long),
            'remaining': torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
            'force': torch.zeros(env.num_envs, 3, device=env.device),
            'last_delta_v': torch.zeros(env.num_envs, 3, device=env.device),
            'push_count': torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
        }
    return env._ranger_push


def reset_nominal(env, env_ids):
    locomotion.reset_nominal(env, env_ids)
    if 'push' not in env.cfg.events:
        return
    state = _push_state(env)
    state['next_step'][env_ids] = round(8./env.step_dt)
    state['remaining'][env_ids] = 0
    state['force'][env_ids] = 0.
    state['last_delta_v'][env_ids] = 0.


def schedule_push(env, env_ids, start_iteration, interval_s, duration_s, speed_range):
    del env_ids
    state = _push_state(env)
    period = round(interval_s/env.step_dt)
    due = env.episode_length_buf >= state['next_step']
    state['next_step'].add_(due.to(torch.long)*period)
    iteration = env.common_step_counter/getattr(env, '_ranger_steps_per_iteration', 36)
    if iteration < start_iteration:
        return
    angle = torch.rand(env.num_envs, device=env.device)*(2.*torch.pi)
    speed = torch.empty(env.num_envs, device=env.device).uniform_(*speed_range)
    delta_v = torch.stack((angle.cos()*speed, angle.sin()*speed, torch.zeros_like(speed)), dim=1)
    mass = env.sim.model.body_mass[:, state['robot_ids']].sum(dim=1)
    force = mass[:, None]*delta_v/duration_s
    ticks = round(duration_s/env.physics_dt)
    state['remaining'] = torch.where(due, ticks, state['remaining'])
    state['force'] = torch.where(due[:, None], force, state['force'])
    state['last_delta_v'] = torch.where(due[:, None], delta_v, state['last_delta_v'])
    state['push_count'].add_(due.to(torch.long))


def apply_push_substep(env):
    state = getattr(env, '_ranger_push', None)
    if state is None:
        return
    force = state['force']*(state['remaining'] > 0)[:, None]
    env.scene['robot'].write_external_wrench_to_sim(
        force[:, None, :], torch.zeros_like(force)[:, None, :], body_ids=state['base_ids'])
    state['remaining'].sub_(1).clamp_min_(0)
