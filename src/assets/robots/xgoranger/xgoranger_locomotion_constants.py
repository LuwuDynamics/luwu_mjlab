"""Ranger locomotion home pose and six XML actuator bindings."""
from math import tau

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from .xgoranger_constants import get_spec, LEG_JOINTS, WHEEL_JOINTS

DEFAULT_LEG_POS = (-1.1415, .2907, -1.1415, .2907)
# Native MuJoCo geom-to-plane distance at the specified pose, no extra clearance.
NOMINAL_BASE_HEIGHT = .15780914702980042
WHEEL_TORQUE_LIMIT = .15
WHEEL_SPEED_LIMIT = 500.0 * tau / 60.0


def get_xgoranger_locomotion_robot_cfg():
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0., 0., NOMINAL_BASE_HEIGHT),
            joint_pos=dict(zip(LEG_JOINTS, DEFAULT_LEG_POS)) | dict.fromkeys(WHEEL_JOINTS, 0.),
            joint_vel={'.*': 0.},
        ),
        collisions=(),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(target_names_expr=LEG_JOINTS, delay_min_lag=3, delay_max_lag=6),
                XmlActuatorCfg(target_names_expr=WHEEL_JOINTS),
            ),
            soft_joint_pos_limit_factor=.9,
        ),
    )
