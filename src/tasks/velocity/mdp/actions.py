"""Task-specific action terms for velocity tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class HeldJointPositionActionCfg(JointPositionActionCfg):
  """Joint position action that withholds policy control after reset."""

  hold_duration_s: float = 2.0
  hold_reset_joint_pos: bool = False

  def build(self, env: ManagerBasedRlEnv) -> HeldJointPositionAction:
    return HeldJointPositionAction(self, env)


class HeldJointPositionAction(JointPositionAction):
  """Hold joint targets for ``hold_duration_s``, then apply policy actions."""

  cfg: HeldJointPositionActionCfg

  def __init__(self, cfg: HeldJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._reset_joint_pos = torch.zeros_like(self._raw_actions) if cfg.hold_reset_joint_pos else None

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if self._reset_joint_pos is not None:
      ids = slice(None) if env_ids is None else env_ids
      self._reset_joint_pos[ids] = self._entity.data.joint_pos[ids][:, self._target_ids]

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    elapsed = self._env.episode_length_buf * self._env.step_dt
    hold_mask = elapsed < self.cfg.hold_duration_s
    if not hold_mask.any():
      return
    self._raw_actions[hold_mask] = 0.0
    self._processed_actions[hold_mask] = (
      self._offset if isinstance(self._offset, float) else self._offset[hold_mask]
    )

  def apply_actions(self) -> None:
    elapsed = self._env.episode_length_buf * self._env.step_dt
    hold_mask = elapsed < self.cfg.hold_duration_s
    if hold_mask.any():
      target = (
        self._entity.data.joint_pos[:, self._target_ids]
        if self._reset_joint_pos is None
        else self._reset_joint_pos
      ).clone()
      if (~hold_mask).any():
        encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
        target[~hold_mask] = self._processed_actions[~hold_mask] - encoder_bias[~hold_mask]
    else:
      encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
      target = self._processed_actions - encoder_bias
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)
