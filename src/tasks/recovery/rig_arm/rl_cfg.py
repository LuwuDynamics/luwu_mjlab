"""RSL-RL policy and training schedule for RIG Arm recovery."""

import math
from pathlib import Path

import torch
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from rsl_rl.modules import MLP
from rsl_rl.modules.distribution import GaussianDistribution

from src.assets.robots.rig_arm.rig_arm_constants import RIG_ARM_HOME
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .mdp import ACTION_RATE_SCHEDULE


class RigArmAngleDistribution(GaussianDistribution):
  @torch.no_grad()
  def init_mlp_weights(self, mlp: MLP) -> None:
    output = mlp[-1]
    torch.nn.init.uniform_(output.weight, -0.001, 0.001)
    output.bias.copy_(output.bias.new_tensor(RIG_ARM_HOME))


class RigArmRecoveryRunner(VelocityOnPolicyRunner):
  def load(self, path, load_cfg=None, strict=True, map_location=None):
    infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
    if self.cfg.get("resume") and (load_cfg is None or load_cfg.get("iteration", False)):
      self.current_learning_iteration += 1
    return infos

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
    env = self.env.unwrapped
    schedule = env.event_manager.get_term_cfg(ACTION_RATE_SCHEDULE)
    schedule.params.update(
      steps_per_iteration=self.cfg["num_steps_per_env"],
      initial_step=env.common_step_counter,
      completed_iterations=self.current_learning_iteration,
    )
    schedule.func(env, None, **schedule.params)
    super().learn(num_learning_iterations, init_at_random_ep_len=False)

  def save(self, path: str, infos=None) -> None:
    super().save(path, infos)
    pose_term = self.env.unwrapped.cfg.observations["actor"].terms["screen_pose"]
    attach_metadata_to_onnx(str(Path(path).with_name("policy.onnx")), {
      "action_type": "absolute_joint_position",
      "action_units": "rad",
      "imu_site": "imu",
      "pose_site": "screen_center",
      "pose_input_enabled": "true" if pose_term.params["enabled"] else "false",
      "initial_joint_positions": list(RIG_ARM_HOME),
    })


def rig_arm_recovery_ppo_cfg(
  experiment_name: str = "rig_arm_recovery",
) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(64, 64, 64), activation="elu",
      distribution_cfg={
        "class_name": f"{__name__}:RigArmAngleDistribution", "init_std": 0.3, "std_type": "log",
      },
    ),
    critic=RslRlModelCfg(hidden_dims=(64, 64, 64), activation="elu"),
    algorithm=RslRlPpoAlgorithmCfg(
      learning_rate=3.0e-4, gamma=0.99, lam=0.95, clip_param=0.2,
      entropy_coef=0.003, desired_kl=0.01, num_learning_epochs=5, num_mini_batches=4,
    ),
    clip_actions=math.radians(135.0),
    seed=42,
    num_steps_per_env=48,
    max_iterations=2000,
    save_interval=50,
    experiment_name=experiment_name,
    logger="tensorboard",
  )
