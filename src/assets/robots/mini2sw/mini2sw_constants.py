"""Unitree Mini2SW constants."""

from functools import partial
from pathlib import Path

import mujoco

from src import SRC_PATH
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

MINI2SW_XML: Path = (
  SRC_PATH / "assets" / "robots" / "mini2sw" / "xmls" / "mini2sw.xml"
)
MINI2SW_WITH_LIDAR_XML = MINI2SW_XML.with_name("mini2sw_with_lidar.xml")
assert MINI2SW_XML.exists()
assert MINI2SW_WITH_LIDAR_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  """Load mesh assets for Mini2SW from the mesh directory referenced by meshdir."""
  assets: dict[str, bytes] = {}
  meshdir_clean = meshdir.rstrip("/")
  mesh_path = (MINI2SW_XML.parent / meshdir_clean).resolve()
  for asset in mesh_path.iterdir():
    if asset.is_file():
      assets[f"{meshdir_clean}/{asset.name}"] = asset.read_bytes()
  return assets


def get_spec(*, with_lidar: bool = False) -> mujoco.MjSpec:
  xml_path = MINI2SW_WITH_LIDAR_XML if with_lidar else MINI2SW_XML
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.assets = get_assets(spec.meshdir)
  return spec


##
# Actuator config.
##

MINI2SW_POSITION_JOINTS = (
  r"^(fl|fr|bl|br)_(hip|thigh|calf)_joint$",
  r"^arm_(yaw|thigh|calf)_joint$",
)
MINI2SW_WHEEL_JOINTS = (r"^(fl|fr|bl|br)_wheel_joint$",)
MINI2SW_WHEEL_TORQUE_LIMIT = 0.105

MINI2SW_XML_ACTUATOR = XmlActuatorCfg(target_names_expr=MINI2SW_POSITION_JOINTS)
MINI2SW_WHEEL_ACTUATOR = XmlActuatorCfg(target_names_expr=MINI2SW_WHEEL_JOINTS)

##
# Keyframes.
##

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.20),
  joint_pos={
    "^(fl|fr|bl|br)_thigh_joint$": 1,
    "^(fl|fr|bl|br)_calf_joint$": 0.0,
    "^(fl|fr|bl|br)_hip_joint$": 0.0,
    "arm_yaw_joint": 0.0,
    "arm_thigh_joint": -1.57,
    "arm_calf_joint": 1.35,
    MINI2SW_WHEEL_JOINTS[0]: 0.0,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

_WHEEL_FOOT_REGEX = r"^(fl|fr|bl|br)_wheel_collision$"

# Only wheel feet collide with ground; all other robot geoms are disabled.
MINI2SW_WALK_COLLISION = CollisionCfg(
  geom_names_expr=(_WHEEL_FOOT_REGEX,),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
  solimp=(0.9, 0.95, 0.023),
  disable_other_geoms=True,
)

# All robot collision geoms touch ground; no self-collision (contype=1, conaffinity=0).
MINI2SW_TURN_COLLISION = CollisionCfg(
  geom_names_expr=(r".*_collision",),
  condim={_WHEEL_FOOT_REGEX: 3, r".*_collision": 1},
  priority={_WHEEL_FOOT_REGEX: 1, ".*": 0},
  friction={_WHEEL_FOOT_REGEX: (0.6,)},
  solimp={_WHEEL_FOOT_REGEX: (0.9, 0.95, 0.023)},
  contype=1,
  conaffinity=0,
  disable_other_geoms=False,
)

##
# Final config.
##

MINI2SW_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(MINI2SW_XML_ACTUATOR, MINI2SW_WHEEL_ACTUATOR),
  soft_joint_pos_limit_factor=0.9,
)


def get_MINI2SW_robot_cfg(*, with_lidar: bool = False) -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(),
    spec_fn=partial(get_spec, with_lidar=with_lidar),
    articulation=MINI2SW_ARTICULATION,
  )


def get_mini2sw_robot_cfg(*, with_lidar: bool = False) -> EntityCfg:
  return get_MINI2SW_robot_cfg(with_lidar=with_lidar)


def get_mini2sw_walk_robot_cfg(*, with_lidar: bool = False) -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(MINI2SW_WALK_COLLISION,),
    spec_fn=partial(get_spec, with_lidar=with_lidar),
    articulation=MINI2SW_ARTICULATION,
  )


def get_mini2sw_turn_robot_cfg(*, with_lidar: bool = False) -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(MINI2SW_TURN_COLLISION,),
    spec_fn=partial(get_spec, with_lidar=with_lidar),
    articulation=MINI2SW_ARTICULATION,
  )
