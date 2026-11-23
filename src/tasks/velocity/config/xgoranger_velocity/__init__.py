"""Register Ranger's simple two-command velocity task."""
from mjlab.tasks.registry import register_mjlab_task
from .env_cfgs import xgoranger_velocity_env_cfg
from .rl_cfg import xgoranger_velocity_ppo_runner_cfg, VelocityRunner

register_mjlab_task(
    task_id='XgoRanger-Velocity-Flat',
    env_cfg=xgoranger_velocity_env_cfg(),
    play_env_cfg=xgoranger_velocity_env_cfg(play=True),
    rl_cfg=xgoranger_velocity_ppo_runner_cfg(),
    runner_cls=VelocityRunner,
)
