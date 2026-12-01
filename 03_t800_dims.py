from pathlib import Path

import mujoco

xml_path = Path(__file__).resolve().parent / "engineai_robotics_native_sdk/assets/resource/t800.xml"
model = mujoco.MjModel.from_xml_path(str(xml_path))

print(f"nq（广义位置维数）= {model.nq}")
print(f"nv（广义速度维数）= {model.nv}")
print(f"nu（控制输入维数）= {model.nu}")
