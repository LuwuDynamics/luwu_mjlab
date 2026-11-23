"""Same 28/31 -> 128 -> 128 -> 64 policy/value networks; six actions."""
from mjlab.rl import MjlabOnPolicyRunner
from src.tasks.velocity.config.xgoranger.rl_cfg import xgoranger_locomotion_ppo_runner_cfg
from .commands import command_limits


class VelocityRunner(MjlabOnPolicyRunner):
    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        self._resume_training = load_cfg is None
        return infos

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if getattr(self, '_resume_training', False) or getattr(self, '_learned', False):
            self.current_learning_iteration += 1
        self._resume_training = False
        env = self.env.unwrapped
        env._ranger_steps_per_iteration = self.cfg['num_steps_per_env']
        # Preserve iteration-based curricula when rollout length changes on resume.
        env.common_step_counter = self.current_learning_iteration * self.cfg['num_steps_per_env']
        env.command_manager.get_term('motion')._update_command()
        print(f'RANGER_VELOCITY_START first_iteration={self.current_learning_iteration} '
              f'updates={num_learning_iterations} steps_per_iteration={self.cfg["num_steps_per_env"]} '
              f'common_step_counter={env.common_step_counter}', flush=True)
        result = super().learn(num_learning_iterations, init_at_random_ep_len=False)
        self._learned = True
        return result

    def save(self, path, infos=None):
        k = self.env.unwrapped.common_step_counter / self.cfg['num_steps_per_env']
        vx, yaw = command_limits(k)
        infos = {**(infos or {}), 'ranger_velocity_curriculum': dict(iteration=k, vx=vx, yaw=yaw)}
        return super().save(path, infos=infos)


def xgoranger_velocity_ppo_runner_cfg():
    cfg = xgoranger_locomotion_ppo_runner_cfg()
    cfg.experiment_name = 'xgoranger_velocity'
    cfg.actor.distribution_cfg['init_std'] = .35
    cfg.num_steps_per_env = 36
    cfg.max_iterations = 10000
    return cfg
