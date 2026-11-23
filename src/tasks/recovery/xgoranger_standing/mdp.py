"""Ground-only random drops, passive release and stable standing success."""
from dataclasses import dataclass
import math
import torch
from mjlab.managers.event_manager import requires_model_fields
from src.assets.robots.xgoranger.xgoranger_constants import DROP_CLEARANCE_M, PASSIVE_DURATION_S
from src.tasks.recovery.xgoranger import mdp as recovery
from src.tasks.velocity.config.xgoranger import mdp as locomotion
from src.tasks.velocity.config.xgoranger_velocity import mdp as velocity


class PassiveWheelTorqueAction(velocity.WheelTorqueAction):
    def apply_actions(self):
        passive = self._ranger_env.episode_length_buf * self._ranger_env.step_dt < PASSIVE_DURATION_S
        self._processed_actions[passive] = 0.
        super().apply_actions()


@dataclass(kw_only=True)
class PassiveWheelTorqueActionCfg(velocity.WheelTorqueActionCfg):
    def build(self, env):
        return PassiveWheelTorqueAction(self, env)


@requires_model_fields('actuator_gainprm', 'actuator_biasprm')
def reset_random_drop(env, env_ids):
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    robot = env.scene['robot']
    if not hasattr(env, '_ranger_drop_geometry'):
        env._ranger_drop_geometry = recovery.DropGeometry(env)
    limits = robot.data.joint_pos_limits[ids].clone()
    limits[..., 0].nan_to_num_(neginf=-math.pi)
    limits[..., 1].nan_to_num_(posinf=math.pi)
    position = limits[..., 0] + torch.rand(len(ids), robot.num_joints, device=env.device) * (limits[..., 1]-limits[..., 0])
    orientation = torch.randn(len(ids), 4, device=env.device)
    orientation /= orientation.norm(dim=1, keepdim=True).clamp_min(1e-8)
    state = robot.data.default_root_state[ids].clone()
    state[:, :3] = env.scene.env_origins[ids]
    state[:, 2] += DROP_CLEARANCE_M - env._ranger_drop_geometry.lowest(orientation, position)
    state[:, 3:7] = orientation
    state[:, 7:] = 0.
    robot.write_joint_state_to_sim(position, torch.zeros_like(position), env_ids=ids)
    robot.write_root_link_pose_to_sim(state[:, :7], env_ids=ids)
    robot.write_root_link_velocity_to_sim(state[:, 7:], env_ids=ids)
    # Only servo gains are gated. Wheel motor gains must remain nominal.
    leg_ids = env.action_manager.get_term('leg_position').ctrl_ids
    rows, cols = torch.meshgrid(ids.to(leg_ids.dtype), leg_ids, indexing='ij')
    env.sim.model.actuator_gainprm[rows, cols] = 0.
    env.sim.model.actuator_biasprm[rows, cols] = 0.
    recovery.reset_recovery_success(env, ids)


def wheel_contacts(env):
    return (env.scene['wheel_ground'].data.found > 0).reshape(env.num_envs, -1)


def only_wheel_support(env):
    return wheel_contacts(env).any(dim=1) & ~velocity.nonwheel_contact(env)


def nonwheel_contact_cost(env):
    return velocity.nonwheel_contact(env).float()


def standing_pose(env, asset_cfg, std):
    error = locomotion.leg_position(env, asset_cfg)
    tilt = torch.acos((-env.scene['robot'].data.projected_gravity_b[:, 2]).clamp(-1., 1.))
    alignment = (1. - tilt/(math.pi/2)).clamp(0., 1.).square()
    return torch.exp(-error.square().mean(dim=1)/std**2) * alignment * recovery.active(env) * ~velocity.nonwheel_contact(env)


def zero_speed_tracking(env, kind, std):
    _, pitch = locomotion.body_angles(env)
    gate = only_wheel_support(env) & (pitch.abs() < math.radians(30.))
    data = env.scene['robot'].data
    value = data.root_link_lin_vel_b[:, 0] if kind == 'vx' else data.root_link_ang_vel_b[:, 2]
    return torch.exp(-value.square()/std**2) * gate * recovery.active(env)


def action_rate_factor(env):
    tilt = torch.acos((-env.scene['robot'].data.projected_gravity_b[:, 2]).clamp(-1., 1.))
    alignment = (1. - tilt/(math.pi/2)).clamp(0., 1.)
    return (.5 + .5*alignment) * recovery.active(env)


def leg_action_rate_l2(env):
    return velocity.leg_action_rate_l2(env) * action_rate_factor(env)


def wheel_action_rate_l2(env):
    return velocity.wheel_action_rate_l2(env) * action_rate_factor(env)


def action_target_l2(env):
    # The raw target penalty also applies during passive drops: the policy can
    # suppress large outputs even while native actuator torques are disabled.
    return velocity.action_target_l2(env)


def standing_success(env, asset_cfg, tilt_tolerance_deg=10., joint_tolerance_deg=10., hold_duration_s=1.5):
    if not hasattr(env, '_ranger_success_hold_steps'):
        recovery.reset_recovery_success(env, slice(None))
    data = env.scene[asset_cfg.name].data
    upright = -data.projected_gravity_b[:, 2] > math.cos(math.radians(tilt_tolerance_deg))
    error = (data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]).abs()
    supported = wheel_contacts(env).all(dim=1) & ~velocity.nonwheel_contact(env)
    qualified = upright & (error < math.radians(joint_tolerance_deg)).all(dim=1) & supported & (recovery.active(env) > 0)
    fresh = env._ranger_success_last_step != env.common_step_counter
    steps = torch.where(qualified, env._ranger_success_hold_steps+1, 0)
    env._ranger_success_hold_steps[fresh] = steps[fresh]
    env._ranger_success[fresh] = steps[fresh] >= math.ceil(hold_duration_s/env.step_dt-1e-9)
    env._ranger_success_last_step[fresh] = env.common_step_counter
    return env._ranger_success
