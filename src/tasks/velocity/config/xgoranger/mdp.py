"""Mixed position/torque control, command tracking and non-terminal knockdowns."""
from dataclasses import dataclass
import math
import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg, JointEffortAction, JointEffortActionCfg
from src.assets.robots.xgoranger.xgoranger_locomotion_constants import WHEEL_SPEED_LIMIT, WHEEL_TORQUE_LIMIT
from .commands import curriculum_at, training_iteration


class LimitedLegAction(JointPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        limits = self._entity.data.joint_pos_limits[:, self._target_ids]
        self._processed_actions.clamp_(limits[..., 0], limits[..., 1])


@dataclass(kw_only=True)
class LimitedLegActionCfg(JointPositionActionCfg):
    def build(self, env):
        return LimitedLegAction(self, env)


class WheelTorqueAction(JointEffortAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        self._processed_actions.clamp_(-WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT)

    def apply_actions(self):
        velocity = self._entity.data.joint_vel[:, self._target_ids]
        effort = self._processed_actions
        outward = (velocity.abs() >= WHEEL_SPEED_LIMIT) & (velocity * effort > 0)
        effort = torch.where(outward, 0., effort)
        self._entity.set_joint_effort_target(effort, joint_ids=self._target_ids)


@dataclass(kw_only=True)
class WheelTorqueActionCfg(JointEffortActionCfg):
    def build(self, env):
        return WheelTorqueAction(self, env)


def body_angles(env):
    w, x, y, z = env.scene['robot'].data.root_link_quat_w.unbind(-1)
    roll = torch.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    pitch = torch.asin((2*(w*y-z*x)).clamp(-1, 1))
    return roll, pitch


def base_height(env):
    return (env.scene['robot'].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2])[:, None]


def angular_velocity(env):
    return env.scene['robot'].data.root_link_ang_vel_b


def linear_velocity(env):
    return env.scene['robot'].data.root_link_lin_vel_b


def gravity(env):
    return env.scene['robot'].data.projected_gravity_b


def leg_position(env, asset_cfg):
    d = env.scene['robot'].data
    return d.joint_pos[:, asset_cfg.joint_ids] - d.default_joint_pos[:, asset_cfg.joint_ids]


def joint_velocity(env, asset_cfg):
    return env.scene['robot'].data.joint_vel[:, asset_cfg.joint_ids]


def last_action(env):
    return env.action_manager.action


def motion_command(env):
    return env.command_manager.get_command('motion')


def contact(env, sensor):
    return (env.scene[sensor].data.found > 0).reshape(env.num_envs, -1).any(dim=1)


def head_contact(env):
    return contact(env, 'head_ground')


def nonwheel_contact(env):
    return contact(env, 'nonwheel_ground') & ~head_contact(env)


def supported(env):
    return contact(env, 'wheel_ground') & ~contact(env, 'nonwheel_ground')


def tracking(env, kind, std):
    target = motion_command(env)
    if kind == 'vx':
        error = linear_velocity(env)[:, 0] - target[:, 0]
    elif kind == 'yaw':
        error = angular_velocity(env)[:, 2] - target[:, 1]
    elif kind == 'height':
        error = base_height(env)[:, 0] - target[:, 2]
    else:
        roll, pitch = body_angles(env)
        error = (pitch - target[:, 3]) if kind == 'pitch' else (roll - target[:, 4])
        error = torch.atan2(error.sin(), error.cos())
    reward = torch.exp(-error.square() / std**2)
    return reward * supported(env) if kind in ('vx', 'yaw') else reward


def home_pose(env, asset_cfg):
    return torch.exp(-leg_position(env, asset_cfg).square().mean(dim=1) / .6**2)


def wheel_overspeed(env, asset_cfg):
    return (joint_velocity(env, asset_cfg).abs() - WHEEL_SPEED_LIMIT).clamp_min(0).square().sum(dim=1)


def reset_nominal(env, env_ids):
    robot = env.scene['robot']
    state = robot.data.default_root_state[env_ids].clone()
    state[:, :3] += env.scene.env_origins[env_ids]
    state[:, :2] += torch.rand(len(env_ids), 2, device=env.device) * .2 - .1
    yaw = torch.rand(len(env_ids), device=env.device) * (2*math.pi) - math.pi
    state[:, 3:7] = 0.
    state[:, 3] = (yaw/2).cos()
    state[:, 6] = (yaw/2).sin()
    state[:, 7:] = 0.
    robot.write_root_link_pose_to_sim(state[:, :7], env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(state[:, 7:], env_ids=env_ids)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos[env_ids],
                                  torch.zeros_like(robot.data.joint_vel[env_ids]), env_ids=env_ids)
    state = push_state(env)
    state['next_step'][env_ids] = round(10. / env.step_dt)
    state['remaining'][env_ids] = 0
    state['torques'][env_ids] = 0
    state['last_velocity_delta'][env_ids] = 0
    state['last_torque'][env_ids] = 0
    base = robot.find_bodies('base_link')[0]
    zero = torch.zeros(len(env_ids), 1, 3, device=env.device)
    robot.write_external_wrench_to_sim(zero, zero, env_ids=env_ids, body_ids=base)


def push_state(env):
    if not hasattr(env, '_ranger_push_state'):
        env._ranger_push_state = dict(
            next_step=torch.full((env.num_envs,), round(10./env.step_dt), device=env.device, dtype=torch.long),
            remaining=torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
            torques=torch.zeros(env.num_envs, 1, 3, device=env.device),
            last_velocity_delta=torch.zeros(env.num_envs, 3, device=env.device),
            last_torque=torch.zeros(env.num_envs, 3, device=env.device))
    return env._ranger_push_state


def random_axis_vector(n, limit, device):
    out = torch.zeros(n, 3, device=device)
    axis = torch.randint(0, 3, (n,), device=device)
    value = (torch.rand(n, device=device)*2-1) * limit
    out[torch.arange(n, device=device), axis] = value
    return out


def scheduled_push(env, env_ids):
    del env_ids
    state = push_state(env)
    robot = env.scene['robot']
    state['remaining'].sub_(1).clamp_min_(0)
    due = env.episode_length_buf >= state['next_step']
    state['next_step'][due] += round(10./env.step_dt)
    strength = curriculum_at(training_iteration(env))['push']
    ids = due.nonzero().flatten()
    if len(ids) and strength > 0:
        delta = random_axis_vector(len(ids), 10.*strength, env.device)
        torque = random_axis_vector(len(ids), 10.*strength, env.device)
        velocity = torch.cat((robot.data.root_link_lin_vel_w[ids], robot.data.root_link_ang_vel_w[ids]), dim=1)
        velocity[:, :3] += delta
        robot.write_root_link_velocity_to_sim(velocity, env_ids=ids)
        state['torques'][ids, 0] = torque
        state['last_velocity_delta'][ids] = delta
        state['last_torque'][ids] = torque
        state['remaining'][ids] = math.ceil(.04 / env.step_dt - 1e-9)
    active = state['remaining'] > 0
    torque = state['torques'] * active[:, None, None]
    robot.write_external_wrench_to_sim(torch.zeros_like(torque), torque,
                                      body_ids=robot.find_bodies('base_link')[0])
