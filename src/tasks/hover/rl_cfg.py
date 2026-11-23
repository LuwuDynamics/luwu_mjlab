from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def hover_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(32, 32),
      activation="tanh",
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.10, "std_type": "log"},
    ),
    critic=RslRlModelCfg(hidden_dims=(128, 128, 64), activation="tanh"),
    algorithm=RslRlPpoAlgorithmCfg(
      learning_rate=3e-4, gamma=0.995, lam=0.95, clip_param=0.2,
      desired_kl=0.012, entropy_coef=0.0, num_learning_epochs=6, num_mini_batches=4,
    ),
    seed=0,
    num_steps_per_env=64,
    max_iterations=160,
    save_interval=20,
    experiment_name="hover_balance_flat_warp",
    logger="tensorboard",
  )
