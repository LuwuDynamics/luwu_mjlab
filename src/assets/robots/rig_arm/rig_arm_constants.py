"""RIG Arm model and default configuration for mjlab."""

from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

RIG_ARM_XML = Path(__file__).resolve().parent / "xmls" / "rig_arm.xml"
RIG_ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5")
RIG_ARM_HOME = (0.0, -0.8, -1.6, 0.0, 0.8)

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.0),
  joint_pos=dict(zip(RIG_ARM_JOINTS, RIG_ARM_HOME, strict=True)),
  joint_vel={".*": 0.0},
)


def get_spec() -> mujoco.MjSpec:
  """Load the MJCF with its meshes available for mjlab scene attachment."""
  spec = mujoco.MjSpec.from_file(str(RIG_ARM_XML))
  mesh_dir = Path(spec.meshdir)
  spec.assets = {
    (mesh_dir / mesh.file).as_posix(): (RIG_ARM_XML.parent / mesh_dir / mesh.file).read_bytes()
    for mesh in spec.meshes if mesh.file
  }
  return spec


def get_rig_arm_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_spec,
    init_state=INIT_STATE,
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlActuatorCfg(target_names_expr=RIG_ARM_JOINTS),),
      soft_joint_pos_limit_factor=0.9,
    ),
  )
