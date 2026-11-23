"""Register flat Ranger locomotion with non-terminal recovery."""
from mjlab.tasks.registry import register_mjlab_task
from .env_cfgs import xgoranger_locomotion_env_cfg
from .rl_cfg import xgoranger_locomotion_ppo_runner_cfg, RangerLocomotionRunner

register_mjlab_task(
    task_id='XgoRanger-Locomotion-Flat',
    env_cfg=xgoranger_locomotion_env_cfg(),
    play_env_cfg=xgoranger_locomotion_env_cfg(play=True),
    rl_cfg=xgoranger_locomotion_ppo_runner_cfg(),
    runner_cls=RangerLocomotionRunner,
)
