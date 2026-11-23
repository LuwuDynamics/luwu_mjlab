"""RIG Arm recovery task registration."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import rig_arm_recovery_env_cfg, rig_arm_repeated_recovery_env_cfg
from .rl_cfg import RigArmRecoveryRunner, rig_arm_recovery_ppo_cfg

register_mjlab_task(
  task_id="RigArm-Recovery-Flat",
  env_cfg=rig_arm_recovery_env_cfg(),
  play_env_cfg=rig_arm_recovery_env_cfg(play=True),
  rl_cfg=rig_arm_recovery_ppo_cfg(),
  runner_cls=RigArmRecoveryRunner,
)

register_mjlab_task(
  task_id="RigArm-RepeatedRecovery-Flat",
  env_cfg=rig_arm_repeated_recovery_env_cfg(),
  play_env_cfg=rig_arm_repeated_recovery_env_cfg(play=True),
  rl_cfg=rig_arm_recovery_ppo_cfg(experiment_name="rig_arm_repeated_recovery"),
  runner_cls=RigArmRecoveryRunner,
)
