import math

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def tars_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(128, 128),
      activation="tanh",
      obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": math.exp(-0.6), "std_type": "log"},
    ),
    critic=RslRlModelCfg(hidden_dims=(256, 256), activation="tanh", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      learning_rate=3e-4, gamma=0.995, lam=0.95, clip_param=0.2, desired_kl=0.012,
      entropy_coef=0.003, value_loss_coef=0.5, use_clipped_value_loss=False,
      num_learning_epochs=5, num_mini_batches=8,
    ),
    seed=0,
    num_steps_per_env=48,
    max_iterations=800,
    save_interval=50,
    experiment_name="tars_getup_warp",
    logger="tensorboard",
  )
