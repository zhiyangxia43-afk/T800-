from pathlib import Path

import mujoco.viewer

xml_path = Path(__file__).resolve().parent / "assets/resource/t800.xml"
mujoco.viewer.launch_from_path(str(xml_path))
