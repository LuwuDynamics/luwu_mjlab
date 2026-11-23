"""Shared MJCF loading and actuator terms for flat-ground robot tasks."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sim import MujocoCfg, SimulationCfg


def load_robot_spec(path: Path) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(path))
  mesh_dir = Path(spec.meshdir)
  spec.assets = {
    (mesh_dir / mesh.file).as_posix(): (path.parent / mesh_dir / mesh.file).read_bytes()
    for mesh in spec.meshes if mesh.file
  }
  return spec


def flat_simulation(timestep: float) -> SimulationCfg:
  return SimulationCfg(
    nconmax=24,
    njmax=96,
    mujoco=MujocoCfg(timestep=timestep, integrator="implicitfast", iterations=20, ls_iterations=10),
  )


def observation_group(**terms: ObservationTermCfg) -> ObservationGroupCfg:
  return ObservationGroupCfg(terms=terms, concatenate_terms=True)


@dataclass(kw_only=True)
class SlewPositionActionCfg(ActionTermCfg):
  joint_names: tuple[str, ...]
  scales: tuple[float, ...]
  speed_limits: tuple[float, ...]
  default_offset: bool = False

  def build(self, env: ManagerBasedRlEnv) -> "SlewPositionAction":
    return SlewPositionAction(self, env)


class SlewPositionAction(ActionTerm):
  """A joint position target with a servo speed limit at the physics timestep."""

  def __init__(self, cfg: SlewPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.joint_ids, _ = self._entity.find_joints(cfg.joint_names, preserve_order=True)
    self._raw = torch.zeros((env.num_envs, self.action_dim), device=env.device)
    self.target = torch.zeros_like(self._raw)
    self.applied = torch.zeros_like(self._raw)
    self.scales = self._raw.new_tensor(cfg.scales)
    self.max_delta = self._raw.new_tensor(cfg.speed_limits) * env.physics_dt
    self.offset = (
      self._entity.data.default_joint_pos[:, self.joint_ids] if cfg.default_offset
      else torch.zeros_like(self._raw)
    )
    self.limits = self._entity.data.default_joint_pos_limits[:, self.joint_ids]

  @property
  def action_dim(self) -> int:
    return len(self.joint_ids)

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def reset(self, env_ids=None) -> None:
    self._raw[env_ids] = 0.0
    pos = self._entity.data.joint_pos[:, self.joint_ids]
    self.applied[env_ids] = pos[env_ids]
    self.target[env_ids] = pos[env_ids]

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw.copy_(actions)
    target = self.offset + self.scales * actions.clamp(-1.0, 1.0)
    self.target.copy_(target.clamp(self.limits[..., 0], self.limits[..., 1]))

  def apply_actions(self) -> None:
    self.applied.add_((self.target - self.applied).clamp(-self.max_delta, self.max_delta))
    self._entity.set_joint_position_target(self.applied, joint_ids=self.joint_ids)
