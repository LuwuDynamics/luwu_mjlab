"""730 g Ranger with explicit body masses and four-servo recovery home pose."""
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

XGORANGER_XML = Path(__file__).parent / "xmls" / "xgoranger.xml"
LEG_JOINTS = ("body2Rshoulder", "Rshoulder2leg", "body2Lshoulder", "Lshoulder2leg")
WHEEL_JOINTS = ("Rleg2wheel", "Lleg2wheel")
DEFAULT_LEG_POS = (-0.6, 0.45, -0.6, 0.45)
DROP_CLEARANCE_M = 0.1
PASSIVE_DURATION_S = 1.0


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(XGORANGER_XML))
    spec.assets = {f"assets/{p.name}": p.read_bytes()
                   for p in (XGORANGER_XML.parent / "assets").glob("*.stl")}
    return spec


INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.15),
    joint_pos=dict(zip(LEG_JOINTS, DEFAULT_LEG_POS)) | {name: 0.0 for name in WHEEL_JOINTS},
    joint_vel={".*": 0.0},
)


def get_xgoranger_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=INIT_STATE,
        spec_fn=get_spec,
        collisions=(),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(target_names_expr=LEG_JOINTS, delay_min_lag=1, delay_max_lag=2),
            ),
            soft_joint_pos_limit_factor=0.9,
        ),
    )
