"""Register the four-servo Ranger recovery task."""
from mjlab.tasks.registry import register_mjlab_task
from .env_cfgs import xgoranger_recovery_env_cfg
from .rl_cfg import xgoranger_recovery_ppo_runner_cfg, XgoRangerOnPolicyRunner

register_mjlab_task(
    task_id="XgoRanger-Recovery-Flat",
    env_cfg=xgoranger_recovery_env_cfg(),
    play_env_cfg=xgoranger_recovery_env_cfg(play=True),
    rl_cfg=xgoranger_recovery_ppo_runner_cfg(),
    runner_cls=XgoRangerOnPolicyRunner,
)
