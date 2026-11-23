"""Forward/yaw commands only, opened gradually after 500 training iterations."""
from dataclasses import dataclass
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg


def command_limits(iteration):
    progress = min(max((float(iteration)-500.)/1500., 0.), 1.)
    return 1.0 * progress, 1.5 * progress


class VelocityCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene['robot']
        self.samples = torch.zeros(self.num_envs, 2, device=self.device)
        self.values = self.samples.clone()
        self.metrics = {name: torch.zeros(self.num_envs, device=self.device)
                        for name in ['error_vx', 'error_yaw', 'curriculum_iteration']}

    @property
    def command(self):
        return self.values

    def _resample_command(self, env_ids):
        self.samples[env_ids] = torch.rand(len(env_ids), 2, device=self.device)*2-1
        mode = torch.rand(len(env_ids), device=self.device)
        self.samples[env_ids[mode < .1]] = 0.
        # 20% pure forward/backward, 20% pure left/right yaw, 50% mixed.
        self.samples[env_ids[(mode >= .1) & (mode < .3)], 1] = 0.
        self.samples[env_ids[(mode >= .3) & (mode < .5)], 0] = 0.

    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        k = self.cfg.play_iteration if self.cfg.play else self._env.common_step_counter / getattr(self._env, '_ranger_steps_per_iteration', 36)
        self.values[ids] = self.samples[ids] * self.values.new_tensor(command_limits(k))
        self.metrics['curriculum_iteration'][ids] = k
        if getattr(self, '_manual', None) is not None and self._manual.value:
            i = self._get_env_idx()
            if env_ids is None or bool((env_ids == i).any()):
                self.values[i] = self.values.new_tensor([slider.value for slider in self._sliders])

    def _update_metrics(self):
        self.metrics['error_vx'] += (self.robot.data.root_link_lin_vel_b[:,0]-self.values[:,0]).abs()/self._env.max_episode_length
        self.metrics['error_yaw'] += (self.robot.data.root_link_ang_vel_b[:,2]-self.values[:,1]).abs()/self._env.max_episode_length

    def create_gui(self, name, server, get_env_idx, **kwargs):
        with server.gui.add_folder('Ranger velocity commands'):
            self._manual = server.gui.add_checkbox('Manual commands', initial_value=False)
            self._sliders = [server.gui.add_slider('Forward m/s', min=-1.0, max=1.0, step=.01, initial_value=0.),
                             server.gui.add_slider('Yaw rad/s', min=-1.5, max=1.5, step=.01, initial_value=0.)]
            button = server.gui.add_button('Zero commands')
            @button.on_click
            def zero(_):
                for slider in self._sliders:
                    slider.value = 0.
        self._get_env_idx = get_env_idx


@dataclass(kw_only=True)
class VelocityCommandCfg(CommandTermCfg):
    play: bool = False
    play_iteration: float = 2000.

    def build(self, env):
        return VelocityCommand(self, env)
