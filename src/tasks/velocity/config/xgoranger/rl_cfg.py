"""PPO settings for 28 -> 128 -> 128 -> 64 -> 6 Ranger control."""
from src.tasks.velocity.config.mini2s_turn.rl_cfg import mini2s_turn_ppo_runner_cfg
from mjlab.rl import MjlabOnPolicyRunner
from .commands import curriculum_at


class RangerLocomotionRunner(MjlabOnPolicyRunner):
    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        self._ranger_resume = load_cfg is None
        return infos

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if getattr(self, '_ranger_resume', False) or getattr(self, '_ranger_learned', False):
            self.current_learning_iteration += 1
        self._ranger_resume = False
        self.env.unwrapped._ranger_steps_per_iteration = self.cfg['num_steps_per_env']
        print(f'RANGER_LOCOMOTION_START first_iteration={self.current_learning_iteration} '
              f'updates={num_learning_iterations} steps_per_iteration={self.cfg["num_steps_per_env"]}', flush=True)
        result = super().learn(num_learning_iterations, init_at_random_ep_len=False)
        self._ranger_learned = True
        return result

    def save(self, path, infos=None):
        env = self.env.unwrapped
        k = env.common_step_counter / self.cfg['num_steps_per_env']
        infos = {**(infos or {}), 'ranger_locomotion_curriculum': dict(iteration=k, **curriculum_at(k))}
        return super().save(path, infos=infos)


def xgoranger_locomotion_ppo_runner_cfg():
    cfg = mini2s_turn_ppo_runner_cfg()
    cfg.actor.hidden_dims = (128, 128, 64)
    cfg.critic.hidden_dims = (128, 128, 64)
    cfg.actor.distribution_cfg['init_std'] = .5
    cfg.algorithm.learning_rate = 3e-4
    cfg.algorithm.entropy_coef = .005
    cfg.algorithm.gamma = .995
    cfg.experiment_name = 'xgoranger_locomotion'
    cfg.num_steps_per_env = 48
    cfg.max_iterations = 10000
    cfg.save_interval = 100
    return cfg
