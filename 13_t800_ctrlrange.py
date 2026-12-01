from pathlib import Path

import mujoco

xml_path = Path(__file__).resolve().parent / "engineai_robotics_native_sdk/assets/resource/t800.xml"
model = mujoco.MjModel.from_xml_path(str(xml_path))

print(f"T800 共有 {model.nu} 个关节电机")
print(f"{'ID':>2}  {'Motor':<28}  {'Joint':<22}  ctrlrange (N·m)")
for motor_id in range(model.nu):
    motor_name = model.actuator(motor_id).name
    joint_id = model.actuator_trnid[motor_id, 0]
    joint_name = model.joint(joint_id).name
    lower, upper = model.actuator_ctrlrange[motor_id]
    print(f"{motor_id:2d}  {motor_name:<28}  {joint_name:<22}  [{lower:g}, {upper:g}]")
