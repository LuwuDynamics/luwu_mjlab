from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def rider2_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(32, 32),
      activation="tanh",
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.03, "std_type": "log"},
    ),
    critic=RslRlModelCfg(hidden_dims=(64, 64), activation="tanh"),
    algorithm=RslRlPpoAlgorithmCfg(
      learning_rate=4e-5, schedule="fixed", gamma=0.997, lam=0.95, clip_param=0.1,
      entropy_coef=0.0, max_grad_norm=0.5, num_learning_epochs=5, num_mini_batches=4,
    ),
    seed=7171,
    num_steps_per_env=64,
    max_iterations=500,
    save_interval=50,
    experiment_name="rider2_balance_flat_warp",
    logger="tensorboard",
  )
