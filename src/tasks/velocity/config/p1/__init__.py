"""Registered P1 flat-ground tasks."""

from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task

from ..mini2s_turn.rl_cfg import mini2s_turn_ppo_runner_cfg
from ..mini2s_walk.rl_cfg import mini2s_walk_ppo_runner_cfg
from .env_cfgs import P1_WALK_STAND_ANGLES, p1_flat_turn_env_cfg, p1_flat_walk_env_cfg
from .rl_cfg import P1OnPolicyRunner, P1RecoveryOnPolicyRunner, p1_ppo_runner_cfg

register_mjlab_task(
  task_id="P1-Walk-Flat",
  env_cfg=p1_flat_walk_env_cfg(),
  play_env_cfg=p1_flat_walk_env_cfg(play=True),
  rl_cfg=p1_ppo_runner_cfg(
    mini2s_walk_ppo_runner_cfg(), "p1_velocity_walk", standing_angles=P1_WALK_STAND_ANGLES,
  ),
  runner_cls=P1OnPolicyRunner,
)

register_mjlab_task(
  task_id="P1-Turn-Flat",
  env_cfg=p1_flat_turn_env_cfg(),
  play_env_cfg=p1_flat_turn_env_cfg(play=True),
  rl_cfg=p1_ppo_runner_cfg(
    replace(mini2s_turn_ppo_runner_cfg(), max_iterations=5000),
    "p1_velocity_turn",
  ),
  runner_cls=P1RecoveryOnPolicyRunner,
)
