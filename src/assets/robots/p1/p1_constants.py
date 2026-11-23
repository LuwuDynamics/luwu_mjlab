"""P1 MJCF, contact settings, and default stance."""

import mujoco

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from src import SRC_PATH

P1_XML = SRC_PATH / "assets" / "robots" / "p1" / "xmls" / "P1.xml"
P1_BASE_BODY = "upperbody"
P1_FOOT_SITES = ("fl", "fr", "rl", "rr")
P1_FOOT_GEOMS = ("lfleg_collision", "rfleg_collision", "lbleg_collision", "rbleg_collision")
P1_BODY_GEOMS = ("upperbody_collision", "lowerbody_collision")

_FOOT_GEOM_PATTERN = "^(?:" + "|".join(P1_FOOT_GEOMS) + ")$"
_JOINT_POS = {
  "fl_leg": 0.42,
  "fr_leg": 0.42,
  "waist": 0.0,
  "rl_leg": 0.6,
  "rr_leg": 0.6,
}
P1_JOINT_NAMES = tuple(_JOINT_POS)
P1_STAND_ANGLES = tuple(_JOINT_POS.values())


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(P1_XML))
  spec.assets = {
    f"{spec.meshdir}/{path.name}": path.read_bytes()
    for path in (P1_XML.parent / spec.meshdir).glob("*.stl")
  }
  return spec


def get_p1_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.0738912677396),
      joint_pos=_JOINT_POS.copy(),
      joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlActuatorCfg(target_names_expr=P1_JOINT_NAMES),),
      soft_joint_pos_limit_factor=0.9,
    ),
    collisions=(
      CollisionCfg(
        geom_names_expr=(r".*_collision$",),
        contype=1,
        conaffinity=0,
        condim={_FOOT_GEOM_PATTERN: 3, r".*": 1},
        priority={_FOOT_GEOM_PATTERN: 1, r".*": 0},
        friction={_FOOT_GEOM_PATTERN: (0.6,)},
      ),
    ),
  )
