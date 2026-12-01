from pathlib import Path

import mujoco

xml_path = Path(__file__).resolve().parent / "engineai_robotics_native_sdk/assets/resource/t800.xml"
model = mujoco.MjModel.from_xml_path(str(xml_path))

print(f"T800 共有 {model.njnt} 个关节")
for joint_id in range(model.njnt):
    name = model.joint(joint_id).name or "（未命名）"
    print(f"ID {joint_id:2d}  {name}")
