"""P1 policy with direct joint-angle outputs."""

from dataclasses import replace
from pathlib import Path

import torch
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from rsl_rl.modules import MLP
from rsl_rl.modules.distribution import GaussianDistribution

from src.assets.robots.p1.p1_constants import P1_JOINT_NAMES, P1_STAND_ANGLES
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import P1_ACTION_RATE_EVENT

_HIDDEN_DIMS = (64, 64, 64)


class P1AngleDistribution(GaussianDistribution):
  """Initialize the policy mean near the standing joint targets."""

  def __init__(
    self, output_dim: int, *, standing_angles: tuple[float, ...] = P1_STAND_ANGLES, **kwargs
  ) -> None:
    super().__init__(output_dim, **kwargs)
    self.standing_angles = standing_angles

  @torch.no_grad()
  def init_mlp_weights(self, mlp: MLP) -> None:
    output = mlp[-1]
    torch.nn.init.uniform_(output.weight, -0.001, 0.001)
    output.bias.copy_(output.bias.new_tensor(self.standing_angles))


class P1OnPolicyRunner(VelocityOnPolicyRunner):
  def save(self, path: str, infos=None):
    super().save(path, infos)
    attach_metadata_to_onnx(
      str(Path(path).with_name("policy.onnx")),
      {
        "action_type": "absolute_joint_position",
        "action_units": "rad",
        "action_offset": [0.0] * len(P1_JOINT_NAMES),
        "command_components": ["lin_vel_x", "ang_vel_z"],
      },
    )


class P1RecoveryOnPolicyRunner(P1OnPolicyRunner):
  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
    if self.cfg.get("resume") and (load_cfg is None or load_cfg.get("iteration", False)):
      # RSL-RL saves the completed zero-based iteration index.
      self.current_learning_iteration += 1
    return infos

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
    env = self.env.unwrapped
    schedule = env.event_manager.get_term_cfg(P1_ACTION_RATE_EVENT)
    steps_per_iteration = self.cfg["num_steps_per_env"]
    schedule.params["steps_per_iteration"] = steps_per_iteration
    schedule.params["step_offset"] = max(
      schedule.params["step_offset"],
      self.current_learning_iteration * steps_per_iteration - env.common_step_counter,
    )
    schedule.func(env, None, **schedule.params)
    # The first rollout must also start with the full one-second settling period.
    super().learn(num_learning_iterations, init_at_random_ep_len=False)


def p1_ppo_runner_cfg(
  base: RslRlOnPolicyRunnerCfg, experiment_name: str,
  *, standing_angles: tuple[float, ...] = P1_STAND_ANGLES,
) -> RslRlOnPolicyRunnerCfg:
  distribution_cfg = base.actor.distribution_cfg
  assert distribution_cfg is not None
  return replace(
    base,
    experiment_name=experiment_name,
    actor=replace(
      base.actor,
      hidden_dims=_HIDDEN_DIMS,
      distribution_cfg={
        **distribution_cfg,
        "class_name": f"{__name__}:P1AngleDistribution",
        "standing_angles": standing_angles,
      },
    ),
    critic=replace(base.critic, hidden_dims=_HIDDEN_DIMS),
  )
