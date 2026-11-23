"""Velocity-compatible networks; transfer weights into a fresh recovery run."""
import torch
from dataclasses import dataclass, fields
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg
from src.tasks.velocity.config.xgoranger_velocity.rl_cfg import xgoranger_velocity_ppo_runner_cfg


class StandingRecoveryRunner(MjlabOnPolicyRunner):
    def _prepare_warm_start(self):
        source = self.cfg.get('warm_start_checkpoint')
        if source and not hasattr(self, '_standing_source'):
            self.load(source, map_location=self.env.device)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        training_load = load_cfg is None
        saved = torch.load(path, map_location='cpu', weights_only=False)
        same_task = bool((saved.get('infos') or {}).get('ranger_standing_recovery'))
        warm_start = training_load and not same_task
        if warm_start:
            load_cfg = {'actor': True, 'critic': True, 'optimizer': False, 'iteration': False, 'rnd': False}
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        self._standing_resume = training_load and same_task
        self._standing_source = str(path)
        if warm_start:
            self.current_learning_iteration = 0
            self.env.unwrapped.common_step_counter = 0
            print('RANGER_STANDING_WARM_START actor_critic_and_normalization=loaded optimizer=new iteration=0', flush=True)
        return infos

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        self._prepare_warm_start()
        if getattr(self, '_standing_resume', False) or getattr(self, '_standing_learned', False):
            self.current_learning_iteration += 1
        self._standing_resume = False
        env = self.env.unwrapped
        env._ranger_steps_per_iteration = self.cfg['num_steps_per_env']
        env.common_step_counter = self.current_learning_iteration*self.cfg['num_steps_per_env']
        env.command_manager.get_term('motion')._update_command()
        print(f'RANGER_STANDING_RECOVERY_START first_iteration={self.current_learning_iteration} '
              f'updates={num_learning_iterations} source={getattr(self, "_standing_source", None)}', flush=True)
        result = super().learn(num_learning_iterations, init_at_random_ep_len=False)
        self._standing_learned = True
        return result

    def save(self, path, infos=None):
        return super().save(path, infos={**(infos or {}), 'ranger_standing_recovery': True})


@dataclass(kw_only=True)
class StandingRecoveryRunnerCfg(RslRlOnPolicyRunnerCfg):
    warm_start_checkpoint: str | None = None


def xgoranger_standing_recovery_ppo_runner_cfg():
    base = xgoranger_velocity_ppo_runner_cfg()
    cfg = StandingRecoveryRunnerCfg(**{f.name: getattr(base, f.name) for f in fields(base) if f.init})
    cfg.experiment_name = 'xgoranger_standing_recovery'
    cfg.max_iterations = 10000
    return cfg
