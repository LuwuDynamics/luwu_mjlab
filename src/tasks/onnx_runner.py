"""mjlab runner with ONNX export for tasks with mixed actuator targets."""

from pathlib import Path

from mjlab.rl import MjlabOnPolicyRunner


class OnnxOnPolicyRunner(MjlabOnPolicyRunner):
  def save(self, path: str, infos=None) -> None:
    super().save(path, {**(infos or {}), "simulation_backend": "mujoco_warp"})
    self.export_policy_to_onnx(str(Path(path).parent))

  def load(
    self, path: str, load_cfg: dict | None = None, strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    infos = super().load(path, load_cfg, strict, map_location)
    if not infos or infos.get("simulation_backend") != "mujoco_warp":
      raise ValueError("This task requires a checkpoint trained with its native MuJoCo Warp environment.")
    return infos
