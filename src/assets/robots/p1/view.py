"""Open P1 in MuJoCo and apply the MJCF joint speed limits on every step."""

from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np


SCENE_PATH = Path(__file__).resolve().parent / "xmls" / "scene_P1.xml"


def step_simulation(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Advance P1 with the hinge speed limits from joint user[0]."""
    speed_limits = model.jnt_user[:, 0]
    limited = (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE) & (speed_limits > 0)
    dofs = model.jnt_dofadr[limited]
    positions = model.jnt_qposadr[limited]
    previous_positions = data.qpos[positions]

    mujoco.mj_step(model, data)

    velocity = data.qvel[dofs]
    limits = speed_limits[limited]
    capped = np.abs(velocity) > limits
    capped_velocity = np.clip(velocity[capped], -limits[capped], limits[capped])
    data.qvel[dofs[capped]] = capped_velocity
    # Keep the hinge displacement consistent with the capped velocity.
    data.qpos[positions[capped]] = previous_positions[capped] + model.opt.timestep * capped_velocity


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data, show_right_ui=True) as viewer:
        with viewer.lock():
            viewer.opt.geomgroup[3] = 0
        while viewer.is_running():
            started = time.perf_counter()
            with viewer.lock():
                step_simulation(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.perf_counter() - started)))


if __name__ == "__main__":
    main()
