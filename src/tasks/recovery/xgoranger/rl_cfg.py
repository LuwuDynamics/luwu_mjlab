"""Mini2S PPO settings with 128, 64, 64 actor and critic hidden layers."""
from src.tasks.velocity.config.mini2s_turn.rl_cfg import mini2s_turn_ppo_runner_cfg
from mjlab.rl import MjlabOnPolicyRunner
from .schedules import begin_action_rate_schedule


class XgoRangerOnPolicyRunner(MjlabOnPolicyRunner):
    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        # Checkpoints store the last completed zero-based iteration. Actor-only
        # playback loads do not constitute a training resume.
        self._ranger_resume_ready = load_cfg is None
        self._ranger_loaded_checkpoint = str(path)
        return infos

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if getattr(self, "_ranger_resume_ready", False) or getattr(self, "_ranger_learned", False):
            self.current_learning_iteration += 1
        self._ranger_resume_ready = False
        self._ranger_run_first_iteration = self.current_learning_iteration
        begin_action_rate_schedule(self.env.unwrapped, self.cfg["num_steps_per_env"])
        print(f"RANGER_RUN_START first_iteration={self.current_learning_iteration} "
              f"additional_iterations={num_learning_iterations} "
              f"checkpoint={getattr(self, '_ranger_loaded_checkpoint', None)}", flush=True)
        # Randomizing the episode clock would bypass the mandatory passive drop.
        result = super().learn(num_learning_iterations, init_at_random_ep_len=False)
        self._ranger_learned = True
        return result

    def save(self, path, infos=None):
        schedule = getattr(self.env.unwrapped, "_ranger_action_rate_schedule_state", None)
        if schedule is not None:
            infos = {**(infos or {}), "ranger_action_rate_schedule": dict(schedule)}
        return super().save(path, infos=infos)


def xgoranger_recovery_ppo_runner_cfg():
    cfg = mini2s_turn_ppo_runner_cfg()
    cfg.actor.hidden_dims = (128, 64, 64)
    cfg.critic.hidden_dims = (128, 64, 64)
    cfg.actor.distribution_cfg["init_std"] = 1.0
    cfg.experiment_name = "xgoranger_recovery"
    cfg.num_steps_per_env = 48
    cfg.max_iterations = 10000
    return cfg
