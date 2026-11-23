from mjlab.tasks.registry import register_mjlab_task

from src.tasks.onnx_runner import OnnxOnPolicyRunner

from .env_cfg import tars_getup_env_cfg
from .rl_cfg import tars_ppo_cfg

register_mjlab_task(
  task_id="Tars-Getup",
  env_cfg=tars_getup_env_cfg(),
  play_env_cfg=tars_getup_env_cfg(play=True),
  rl_cfg=tars_ppo_cfg(),
  runner_cls=OnnxOnPolicyRunner,
)
