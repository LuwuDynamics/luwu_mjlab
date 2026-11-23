from mjlab.tasks.registry import register_mjlab_task

from src.tasks.onnx_runner import OnnxOnPolicyRunner

from .env_cfg import rider2_env_cfg
from .rl_cfg import rider2_ppo_cfg

register_mjlab_task(
  task_id="Rider2-Balance-Flat",
  env_cfg=rider2_env_cfg(),
  play_env_cfg=rider2_env_cfg(play=True),
  rl_cfg=rider2_ppo_cfg(),
  runner_cls=OnnxOnPolicyRunner,
)
