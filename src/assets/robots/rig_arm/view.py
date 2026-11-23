"""Open the RIG Arm scene in the MuJoCo viewer."""

from pathlib import Path

import mujoco
import mujoco.viewer

SCENE_PATH = Path(__file__).resolve().parent / "xmls" / "scene_rig_arm.xml"


def main() -> None:
  model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
  mujoco.mj_forward(model, data)
  mujoco.viewer.launch(model, data, show_left_ui=True, show_right_ui=True)


if __name__ == "__main__":
  main()
