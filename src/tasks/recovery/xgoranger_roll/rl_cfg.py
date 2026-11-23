"""Keep the standing recovery PPO networks and give each roll its own run."""

from mjlab.rl import MjlabOnPolicyRunner

from src.tasks.recovery.xgoranger_standing.rl_cfg import (
    xgoranger_standing_recovery_ppo_runner_cfg,
)


class RangerRollRunner(MjlabOnPolicyRunner):
    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        self._resume_training = load_cfg is None
        return infos

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        source = self.cfg.get("warm_start_checkpoint")
        if source and not (getattr(self, "_resume_training", False) or getattr(self, "_learned", False)):
            infos = self.load(
                source,
                load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False, "rnd": False},
                strict=True,
                map_location=self.env.device,
            )
            if not (infos or {}).get("ranger_standing_recovery"):
                raise ValueError(f"Roll warm start requires a Ranger standing recovery checkpoint: {source}")
            print(f"RANGER_ROLL_WARM_START source={source} actor_critic=loaded optimizer=new iteration=0", flush=True)
        if getattr(self, "_resume_training", False) or getattr(self, "_learned", False):
            self.current_learning_iteration += 1
        self._resume_training = False
        env = self.env.unwrapped
        env._ranger_roll_steps_per_iteration = self.cfg["num_steps_per_env"]
        env.common_step_counter = self.current_learning_iteration * self.cfg["num_steps_per_env"]
        # Use the correct curriculum stage from the first reset, including on resume.
        self.env.reset()
        result = super().learn(num_learning_iterations, init_at_random_ep_len=False)
        self._learned = True
        return result


def xgoranger_roll_ppo_runner_cfg(experiment_name):
    cfg = xgoranger_standing_recovery_ppo_runner_cfg()
    cfg.experiment_name = experiment_name
    return cfg
