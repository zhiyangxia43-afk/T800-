from pathlib import Path

import mujoco

xml_path = Path(__file__).resolve().parent / "engineai_robotics_native_sdk/assets/resource/t800.xml"
model = mujoco.MjModel.from_xml_path(str(xml_path))

print(f"身体部件数量（含世界刚体 world）：{model.nbody}")
print(f"关节数量：{model.njnt}")
print(f"电机数量：{model.nu}")
