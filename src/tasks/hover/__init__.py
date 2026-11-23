from mjlab.tasks.registry import register_mjlab_task

from src.tasks.onnx_runner import OnnxOnPolicyRunner

from .env_cfg import hover_env_cfg
from .rl_cfg import hover_ppo_cfg

register_mjlab_task(
  task_id="Hover-Balance-Flat",
  env_cfg=hover_env_cfg(),
  play_env_cfg=hover_env_cfg(play=True),
  rl_cfg=hover_ppo_cfg(),
  runner_cls=OnnxOnPolicyRunner,
)
