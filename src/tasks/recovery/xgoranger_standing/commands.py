"""Keep the existing two velocity observation slots identically zero."""
from dataclasses import dataclass
from src.tasks.velocity.config.xgoranger_velocity.commands import VelocityCommand, VelocityCommandCfg


class ZeroVelocityCommand(VelocityCommand):
    def _resample_command(self, env_ids):
        self.samples[env_ids] = 0.

    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.values[ids] = 0.
        self.metrics['curriculum_iteration'][ids] = 0.

    def create_gui(self, name, server, get_env_idx, **kwargs):
        pass


@dataclass(kw_only=True)
class ZeroVelocityCommandCfg(VelocityCommandCfg):
    def build(self, env):
        return ZeroVelocityCommand(self, env)
