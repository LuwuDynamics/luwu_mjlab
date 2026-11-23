"""Directed pitch rotation, drift limits, and a stable two-wheel landing."""

from dataclasses import dataclass
import math

import torch

from src.assets.robots.xgoranger.xgoranger_locomotion_constants import NOMINAL_BASE_HEIGHT
from src.tasks.recovery.xgoranger.mdp import DropGeometry
from src.tasks.recovery.xgoranger_standing.mdp import wheel_contacts
from src.tasks.velocity.config.xgoranger import mdp as locomotion
from src.tasks.velocity.config.xgoranger_velocity.mdp import nonwheel_contact


LANDING_START = math.radians(260.0)
LANDING_FULL = math.radians(330.0)
DIRECTION_END = math.radians(300.0)
CONTACT_PENALTY_START = math.radians(270.0)
XY_LIMIT_M = 0.5
TUCK_LEG_POS = (-0.60, 0.80, -0.60, 0.80)


@dataclass
class RollState:
    previous_pitch: torch.Tensor
    angle: torch.Tensor
    max_angle: torch.Tensor
    direction_score: torch.Tensor
    start_xy: torch.Tensor
    xy_distance: torch.Tensor
    hold_steps: torch.Tensor
    last_step: int = -1


def _state(env):
    if not hasattr(env, "_ranger_roll"):
        zeros = torch.zeros(env.num_envs, device=env.device)
        env._ranger_roll = RollState(
            previous_pitch=zeros.clone(),
            angle=zeros.clone(),
            max_angle=zeros.clone(),
            direction_score=zeros.clone(),
            start_xy=zeros.new_zeros((env.num_envs, 2)),
            xy_distance=zeros.clone(),
            hold_steps=zeros.long(),
        )
    return env._ranger_roll


def reset_roll(env, env_ids, direction, asset_cfg, play):
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    robot = env.scene[asset_cfg.name]
    if not hasattr(env, "_ranger_roll_geometry"):
        env._ranger_roll_geometry = DropGeometry(env)

    # Positive rotation about +Y tips Ranger's +X front toward the floor.
    n = len(ids)
    zeros = torch.zeros(n, device=env.device)
    mid_roll = torch.zeros(n, dtype=torch.bool, device=env.device)
    phase = zeros
    pitch = zeros
    joint_pos = robot.data.default_joint_pos[ids].clone()
    root_state = robot.data.default_root_state[ids].clone()
    root_state[:, 7:] = 0.0
    if not play:
        iteration = env.common_step_counter / getattr(env, "_ranger_roll_steps_per_iteration", 36)
        mid_probability = 0.5 - 0.15 * (iteration >= 3000) - 0.15 * (iteration >= 6000)
        mid_roll = torch.rand(n, device=env.device) < mid_probability
        phase = torch.where(mid_roll, torch.rand_like(zeros).mul(math.radians(290.0)) + math.radians(50.0), zeros)
        standing_pitch = (2.0 * torch.rand_like(zeros) - 1.0) * math.radians(3.0)
        pitch = direction * torch.where(mid_roll, phase, standing_pitch)
        home = joint_pos[:, asset_cfg.joint_ids]
        tuck = home.new_tensor(TUCK_LEG_POS)
        fraction = (0.3 + 0.7 * torch.rand_like(zeros))[:, None]
        folded = home.lerp(tuck, fraction) + 0.05 * torch.randn_like(home)
        limits = robot.data.joint_pos_limits[ids][:, asset_cfg.joint_ids]
        folded.clamp_(limits[..., 0], limits[..., 1])
        joint_pos[:, asset_cfg.joint_ids] = torch.where(mid_roll[:, None], folded, home)
        root_state[:, 11] = direction * mid_roll * (3.0 * torch.rand_like(zeros))

    quat = torch.zeros_like(root_state[:, 3:7])
    quat[:, 0] = (pitch / 2.0).cos()
    quat[:, 2] = (pitch / 2.0).sin()
    root_state[:, :3] = env.scene.env_origins[ids]
    root_state[:, 2] += 0.0005 - env._ranger_roll_geometry.lowest(quat, joint_pos)
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=ids)
    robot.write_root_link_pose_to_sim(torch.cat((root_state[:, :3], quat), dim=1), env_ids=ids)
    robot.write_root_link_velocity_to_sim(root_state[:, 7:], env_ids=ids)

    state = _state(env)
    state.previous_pitch[ids] = torch.atan2(pitch.sin(), pitch.cos())
    state.angle[ids] = phase
    state.max_angle[ids] = phase
    state.direction_score[ids] = 0.0
    state.start_xy[ids] = root_state[:, :2]
    state.xy_distance[ids] = 0.0
    state.hold_steps[ids] = 0


def _update_roll(env, direction):
    state = _state(env)
    step = env.common_step_counter
    if state.last_step == step:
        return
    state.last_step = step

    data = env.scene["robot"].data
    gx, gy, gz = data.projected_gravity_b.unbind(dim=-1)
    # Unwrap the pitch of gravity in the sagittal plane across +/-180 degrees.
    pitch = torch.atan2(gx, -gz)
    difference = pitch - state.previous_pitch
    delta = direction * torch.atan2(difference.sin(), difference.cos())
    state.previous_pitch.copy_(pitch)
    # |gy| is zero in a sagittal roll. Fade between 30 and 60 degrees off-axis.
    flat = ((math.sqrt(0.75) - gy.abs()) / (math.sqrt(0.75) - 0.5)).clamp(0.0, 1.0)
    angle = state.angle + torch.nan_to_num(delta * flat, nan=0.0)
    increase = angle > state.angle
    decrease = angle < state.angle
    state.angle.copy_(angle)
    state.max_angle.copy_(torch.maximum(state.max_angle, angle))
    # Switching to landing is irreversible within the episode.
    state.direction_score.copy_((increase.float() - 1.5 * decrease.float()) * (state.max_angle <= DIRECTION_END))
    xy = data.root_link_pos_w[:, :2]
    state.xy_distance.copy_((xy - state.start_xy).norm(dim=1))


def max_roll_angle(env):
    return _state(env).max_angle


def roll_direction(env):
    return _state(env).direction_score


def landing_ground_contact(env):
    return (nonwheel_contact(env) & (_state(env).max_angle > CONTACT_PENALTY_START)).float()


def xy_drift(env):
    return _state(env).xy_distance


def xy_limit_failure(env):
    return _state(env).xy_distance > XY_LIMIT_M


def deadline_failure(env):
    terminations = env.termination_manager
    return (
        (env.episode_length_buf >= env.max_episode_length)
        & ~terminations.get_term("success")
        & ~terminations.get_term("xy_limit_failure")
    )


def leg_symmetry(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    # LEG_JOINTS orders the right pair before the left pair, with matching axes.
    right_pos, left_pos = data.joint_pos[:, asset_cfg.joint_ids].split(2, dim=1)
    right_vel, left_vel = data.joint_vel[:, asset_cfg.joint_ids].split(2, dim=1)
    position_error = (right_pos - left_pos).square().mean(dim=1) / 0.25**2
    velocity_error = (right_vel - left_vel).square().mean(dim=1) / 2.0**2
    return torch.exp(-position_error - velocity_error)


def landing(env, asset_cfg):
    phase = _state(env).angle
    gate = ((phase - LANDING_START) / (LANDING_FULL - LANDING_START)).clamp(0.0, 1.0)
    gate = gate.square() * (3.0 - 2.0 * gate)
    data = env.scene[asset_cfg.name].data
    upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 1.0).square()
    height = locomotion.base_height(env).squeeze(1) - NOMINAL_BASE_HEIGHT
    height_score = torch.exp(-height.square() / 0.045**2)
    leg_error = locomotion.leg_position(env, asset_cfg)
    pose_score = torch.exp(-leg_error.square().mean(dim=1) / 0.25**2)
    wheel_support = wheel_contacts(env).all(dim=1) & ~nonwheel_contact(env)
    speed_sq = data.root_link_lin_vel_w.square().sum(dim=1)
    settled = wheel_support * torch.exp(-speed_sq / 0.25**2)
    return gate * (0.35 * upright + 0.2 * height_score + 0.25 * pose_score + 0.2 * settled)


def pitch_overspeed(env):
    omega = env.scene["robot"].data.root_link_ang_vel_b[:, 1]
    return (omega.abs() - 7.0).clamp_min(0.0).square()


def off_axis_rotation(env):
    omega = env.scene["robot"].data.root_link_ang_vel_b
    return omega[:, 0].square() + omega[:, 2].square()


def roll_success(env, direction, asset_cfg):
    state = _state(env)
    if state.last_step != env.common_step_counter:
        # Terminations run before rewards, so both managers use the same update.
        _update_roll(env, direction)
        data = env.scene[asset_cfg.name].data
        error = locomotion.leg_position(env, asset_cfg).abs().amax(dim=1)
        ten_degrees = math.radians(10.0)
        upright = -data.projected_gravity_b[:, 2] > math.cos(ten_degrees)
        stopped = (data.root_link_lin_vel_w.norm(dim=1) < 0.2) & (data.root_link_ang_vel_w.norm(dim=1) < 0.7)
        supported = wheel_contacts(env).all(dim=1) & ~nonwheel_contact(env)
        completed = (state.angle >= math.radians(345.0)) & (state.angle <= math.radians(375.0))
        qualified = completed & upright & (error < ten_degrees) & stopped & supported & ~xy_limit_failure(env)
        state.hold_steps.copy_(torch.where(qualified, state.hold_steps + 1, 0))
    return state.hold_steps >= math.ceil(0.5 / env.step_dt - 1e-9)
