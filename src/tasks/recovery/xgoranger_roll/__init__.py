"""Ranger's independently trained forward and backward rolls."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import xgoranger_roll_env_cfg
from .rl_cfg import RangerRollRunner, xgoranger_roll_ppo_runner_cfg


for task_id, direction, experiment_name in (
    ("XgoRanger-Forward-Roll-Flat", 1, "xgoranger_forward_roll"),
    ("XgoRanger-Backward-Roll-Flat", -1, "xgoranger_backward_roll"),
):
    register_mjlab_task(
        task_id=task_id,
        env_cfg=xgoranger_roll_env_cfg(direction=direction),
        play_env_cfg=xgoranger_roll_env_cfg(direction=direction, play=True),
        rl_cfg=xgoranger_roll_ppo_runner_cfg(experiment_name),
        runner_cls=RangerRollRunner,
    )
