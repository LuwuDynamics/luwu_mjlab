"""Ranger random drops, exact passive interval, and recovery rewards."""
from dataclasses import dataclass
import math

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.event_manager import requires_model_fields
from ..drop_geometry import DropGeometry

from src.assets.robots.xgoranger.xgoranger_constants import (
    LEG_JOINTS, DROP_CLEARANCE_M, PASSIVE_DURATION_S,
)


class PassiveDropJointPositionAction(JointPositionAction):
    """Disable native servo gain AND bias during the first second of each episode.

    Setting a position target to zero still produces servo torque. Gating both
    fields guarantees zero actuator force, including with delayed commands and
    joint-limit overshoot. Passive joint damping remains active.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        model = env.sim.mj_model
        self.ctrl_ids = torch.tensor([model.actuator("robot/" + n).id for n in LEG_JOINTS],
                                     device=self.device)
        self.nominal_gain = torch.tensor(model.actuator_gainprm[self.ctrl_ids.cpu().numpy()].copy(),
                                          device=self.device, dtype=torch.float32)
        self.nominal_bias = torch.tensor(model.actuator_biasprm[self.ctrl_ids.cpu().numpy()].copy(),
                                          device=self.device, dtype=torch.float32)

    def process_actions(self, actions):
        super().process_actions(actions)
        self._raw_actions[self._env.episode_length_buf * self._env.step_dt < self.cfg.passive_duration_s] = 0
        limits = self._entity.data.joint_pos_limits[:, self._target_ids]
        self._processed_actions.clamp_(min=limits[..., 0], max=limits[..., 1])

    def apply_actions(self):
        enabled = (self._env.episode_length_buf * self._env.step_dt >= self.cfg.passive_duration_s)
        model = self._env.sim.model
        model.actuator_gainprm[:, self.ctrl_ids] = self.nominal_gain[None] * enabled[:, None, None]
        model.actuator_biasprm[:, self.ctrl_ids] = self.nominal_bias[None] * enabled[:, None, None]
        super().apply_actions()


@dataclass(kw_only=True)
class PassiveDropJointPositionActionCfg(JointPositionActionCfg):
    passive_duration_s: float = PASSIVE_DURATION_S

    def build(self, env):
        return PassiveDropJointPositionAction(self, env)


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def reset_random_drop(env, env_ids):
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    robot = env.scene["robot"]
    if not hasattr(env, "_ranger_drop_geometry"):
        env._ranger_drop_geometry = DropGeometry(env)
    n = len(ids)
    limits = robot.data.joint_pos_limits[ids].clone()
    # Wheel angles do not have limits; randomize over one complete turn.
    limits[..., 0].nan_to_num_(neginf=-math.pi)
    limits[..., 1].nan_to_num_(posinf=math.pi)
    pos = limits[..., 0] + torch.rand(n, robot.num_joints, device=env.device) * (limits[..., 1]-limits[..., 0])
    vel = torch.zeros_like(pos)
    # Normalized iid Gaussian quaternion is uniform on SO(3).
    orientation = torch.randn(n, 4, device=env.device)
    orientation /= orientation.norm(dim=1, keepdim=True).clamp_min(1e-8)
    state = robot.data.default_root_state[ids].clone()
    state[:, :3] = env.scene.env_origins[ids]
    state[:, 2] += DROP_CLEARANCE_M - env._ranger_drop_geometry.lowest(orientation, pos)
    state[:, 3:7] = orientation
    state[:, 7:] = 0
    robot.write_joint_state_to_sim(pos, vel, env_ids=ids)
    robot.write_root_link_pose_to_sim(state[:, :7], env_ids=ids)
    robot.write_root_link_velocity_to_sim(state[:, 7:], env_ids=ids)
    env.sim.model.actuator_gainprm[ids] = 0
    env.sim.model.actuator_biasprm[ids] = 0
    reset_recovery_success(env, ids)


def active(env):
    return (env.episode_length_buf * env.step_dt >= PASSIVE_DURATION_S).float()


def upright(env):
    gravity = env.scene["robot"].data.projected_gravity_b
    error = gravity.clone()
    error[:, 2] += 1  # g - [0, 0, -1]
    # For unit projected gravity this equals (1 - g_z) / 2. Use the full
    # target vector explicitly: closer to [0, 0, -1] always scores higher.
    return (1 - .25 * error.square().sum(dim=1)).clamp(0, 1) * active(env)


def base_ground_contact(env):
    """Only base-link versus terrain counts; robot self contacts do not count."""
    return (env.scene["base_ground_contact"].data.found > 0).any(dim=1)


def base_ground_collision(env):
    """Unit per-step collision cost, compensating RewardManager dt scaling."""
    return base_ground_contact(env).float() / env.step_dt


def pose(env, asset_cfg, std=0.125, alignment_power=2.):
    robot = env.scene[asset_cfg.name]
    error = robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
    # Squared alignment rewards recovery across a broader tilt range.
    # 0 deg -> 1, 45 deg -> 1/4, >=90 deg -> 0; no hard gate below 90 deg.
    alignment = (1 - tilt / (math.pi / 2)).clamp(0, 1).pow(alignment_power)
    clear_base = (~base_ground_contact(env)).to(error.dtype)
    return torch.exp(-error.square().mean(dim=1) / std**2) * alignment * active(env) * clear_base


def hold_still(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    up = robot.data.projected_gravity_b[:, 2] < -0.75
    close = (robot.data.joint_pos[:, asset_cfg.joint_ids] -
             robot.data.default_joint_pos[:, asset_cfg.joint_ids]).abs().amax(dim=1) < .2
    # Wheels have no position target. Only base motion is penalized after recovery.
    return (robot.data.root_link_lin_vel_w.square().sum(dim=1) +
            .1 * robot.data.root_link_ang_vel_w.square().sum(dim=1)) * up * close * active(env)


def action_rate_l2(env):
    """Keep half the action-change cost fixed; scale half with upright alignment."""
    gravity = env.scene["robot"].data.projected_gravity_b
    tilt = torch.acos((-gravity[:, 2]).clamp(-1, 1))
    alignment = (1 - tilt / (math.pi / 2)).clamp(0, 1)
    change = env.action_manager.action - env.action_manager.prev_action
    return change.square().sum(dim=1) * (.5 + .5 * alignment)


def reset_recovery_success(env, env_ids):
    if not hasattr(env, "_ranger_success_hold_steps"):
        env._ranger_success_hold_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        env._ranger_success = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        env._ranger_success_last_step = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
    env._ranger_success_hold_steps[env_ids] = 0
    env._ranger_success[env_ids] = False
    env._ranger_success_last_step[env_ids] = env.common_step_counter


def recovery_success(env, asset_cfg, tilt_tolerance_deg=10., joint_tolerance_deg=10., hold_duration_s=1.5):
    """Succeed after continuously meeting both angle limits for 1.5 seconds.

    Only the four controlled leg joints participate; passive wheel angles have
    no target. Counting begins after the passive first second. Repeated reads
    during the same control step cannot advance the hold timer.
    """
    if not hasattr(env, "_ranger_success_hold_steps"):
        reset_recovery_success(env, slice(None))
    robot = env.scene[asset_cfg.name]
    upright = -robot.data.projected_gravity_b[:, 2] > math.cos(math.radians(tilt_tolerance_deg))
    error = (robot.data.joint_pos[:, asset_cfg.joint_ids] -
             robot.data.default_joint_pos[:, asset_cfg.joint_ids]).abs()
    pose_ok = (error < math.radians(joint_tolerance_deg)).all(dim=1)
    qualified = upright & pose_ok & (env.episode_length_buf * env.step_dt > PASSIVE_DURATION_S)
    fresh = env._ranger_success_last_step != env.common_step_counter
    steps = torch.where(qualified, env._ranger_success_hold_steps + 1, 0)
    env._ranger_success_hold_steps[fresh] = steps[fresh]
    required = math.ceil(hold_duration_s / env.step_dt - 1e-9)
    env._ranger_success[fresh] = steps[fresh] >= required
    env._ranger_success_last_step[fresh] = env.common_step_counter
    return env._ranger_success


def deadline_failure(env):
    # Success is evaluated first, and wins if its hold completes at the deadline.
    return ((env.episode_length_buf >= env.max_episode_length) &
            ~env.termination_manager.get_term("success"))


def recovery_success_bonus(env):
    # A unit terminal impulse, compensating RewardManager's step_dt scaling.
    # Its configured weight is the actual one-time successful-episode bonus.
    return env.termination_manager.get_term("success").float() / env.step_dt


def recovery_deadline_penalty(env):
    # Same unit-impulse convention: weight -10 means exactly -10 on failure.
    return env.termination_manager.get_term("deadline_failure").float() / env.step_dt
