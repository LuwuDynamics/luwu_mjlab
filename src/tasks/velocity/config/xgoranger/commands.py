"""Five independent commands with iteration-based training curricula."""
from dataclasses import dataclass
import math
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from src.assets.robots.xgoranger.xgoranger_locomotion_constants import NOMINAL_BASE_HEIGHT


def curriculum_at(iteration):
    k = max(float(iteration), 0.)
    speed = min(max((k - 500.) / 1500., 0.), 1.)
    pitch = 0. if k < 1000 else math.radians(20. + 25. * min((k - 1000.) / 2000., 1.))
    return dict(vx=.5 * speed, yaw_rate=2. * speed, pitch=pitch,
                height=.02 if k >= 3000 else 0., roll=math.radians(20.) if k >= 3000 else 0.,
                push=min(max((k - 1000.) / 4000., 0.), 1.))


def training_iteration(env):
    return env.common_step_counter / getattr(env, '_ranger_steps_per_iteration', 48)


class RangerMotionCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene['robot']
        self.sample = torch.zeros(self.num_envs, 5, device=self.device)
        self.value = self.sample.clone()
        self.value[:, 2] = NOMINAL_BASE_HEIGHT
        for key in ['error_vx', 'error_yaw', 'error_height', 'error_pitch', 'error_roll']:
            self.metrics[key] = torch.zeros(self.num_envs, device=self.device)
        self.metrics['curriculum_iteration'] = torch.zeros(self.num_envs, device=self.device)
        self.metrics['push_fraction'] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self):
        return self.value

    def _resample_command(self, env_ids):
        self.sample[env_ids] = torch.rand(len(env_ids), 5, device=self.device) * 2 - 1
        standing = torch.rand(len(env_ids), device=self.device) < .1
        self.sample[env_ids[standing], :2] = 0.

    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        k = self.cfg.play_iteration if self.cfg.play else training_iteration(self._env)
        c = curriculum_at(k)
        scales = self.sample.new_tensor([c['vx'], c['yaw_rate'], c['height'], c['pitch'], c['roll']])
        self.value[ids] = self.sample[ids] * scales
        self.value[ids, 2] += NOMINAL_BASE_HEIGHT
        self.metrics['curriculum_iteration'][ids] = k
        self.metrics['push_fraction'][ids] = c['push']

    def _update_metrics(self):
        from .mdp import body_angles, base_height
        roll, pitch = body_angles(self._env)
        errors = [(self.robot.data.root_link_lin_vel_b[:, 0] - self.value[:, 0]).abs(),
                  (self.robot.data.root_link_ang_vel_b[:, 2] - self.value[:, 1]).abs(),
                  (base_height(self._env)[:, 0] - self.value[:, 2]).abs(),
                  (pitch - self.value[:, 3]).abs(), (roll - self.value[:, 4]).abs()]
        for key, error in zip(['error_vx', 'error_yaw', 'error_height', 'error_pitch', 'error_roll'], errors):
            self.metrics[key] += error / self._env.max_episode_length

    def create_gui(self, name, server, get_env_idx, **kwargs):
        with server.gui.add_folder('Ranger commands'):
            enabled = server.gui.add_checkbox('Manual commands', initial_value=False)
            sliders = [server.gui.add_slider(label, min=lo, max=hi, step=step, initial_value=value)
                       for label, lo, hi, step, value in [
                           ('Forward m/s', -.5, .5, .01, 0.), ('Yaw rad/s', -2., 2., .01, 0.),
                           ('Base height m', NOMINAL_BASE_HEIGHT-.02, NOMINAL_BASE_HEIGHT+.02, .001, NOMINAL_BASE_HEIGHT),
                           ('Pitch deg', -45., 45., 1., 0.), ('Roll deg', -20., 20., 1., 0.)]]
        original = self._update_command
        def with_gui(env_ids=None):
            original(env_ids)
            i = get_env_idx()
            if enabled.value and (env_ids is None or bool((env_ids == i).any())):
                self.value[i] = self.value.new_tensor([s.value if j < 3 else math.radians(s.value)
                                                      for j, s in enumerate(sliders)])
        self._update_command = with_gui


@dataclass(kw_only=True)
class RangerMotionCommandCfg(CommandTermCfg):
    play: bool = False
    play_iteration: float = 10000.

    def build(self, env):
        return RangerMotionCommand(self, env)
