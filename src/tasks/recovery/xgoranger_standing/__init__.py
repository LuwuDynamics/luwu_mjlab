"""Six-action Ranger random-drop recovery to its balanced standing pose."""
from mjlab.tasks.registry import register_mjlab_task
from .env_cfgs import xgoranger_standing_recovery_env_cfg
from .rl_cfg import StandingRecoveryRunner, xgoranger_standing_recovery_ppo_runner_cfg

register_mjlab_task(
    task_id='XgoRanger-Standing-Recovery-Flat',
    env_cfg=xgoranger_standing_recovery_env_cfg(),
    play_env_cfg=xgoranger_standing_recovery_env_cfg(play=True),
    rl_cfg=xgoranger_standing_recovery_ppo_runner_cfg(),
    runner_cls=StandingRecoveryRunner,
)
