"""View the static Ranger scene in the default pose."""
from pathlib import Path
import mujoco
import mujoco.viewer

if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "xmls/scene_xgoranger.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.viewer.launch(model, data)
