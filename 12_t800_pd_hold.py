import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


def make_pd_controller(model, data):
    # 按电机查找关节，再分别取角度和角速度的下标，跳过浮动基座。
    joint_ids = model.actuator_trnid[:, 0]
    qpos_ids = model.jnt_qposadr[joint_ids]
    qvel_ids = model.jnt_dofadr[joint_ids]
    target = data.qpos[qpos_ids].copy()

    # T800 的电机顺序：前 13 个控制双腿和腰，其余 12 个控制双臂和头。
    kp = np.array([3000.0] * 13 + [800.0] * 12)  # N·m/rad
    kd = np.array([30.0] * 13 + [4.0] * 12)      # N·m·s/rad
    lower, upper = model.actuator_ctrlrange.T

    def apply_pd():
        error = target - data.qpos[qpos_ids]
        torque = kp * error - kd * data.qvel[qvel_ids]  # 目标角速度为零
        # 这 25 个电机的传动比均为 1，控制输入就是关节力矩。
        data.ctrl[:] = np.clip(torque, lower, upper)

    return apply_pd


def main():
    xml_path = Path(__file__).resolve().parent / "engineai_robotics_native_sdk/assets/resource/t800.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    apply_pd = make_pd_controller(model, data)

    # 物理仿真每步都执行 PD，窗口约每秒刷新 60 次。
    steps_per_frame = max(1, round(1 / (60 * model.opt.timestep)))
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.monotonic()
            for _ in range(steps_per_frame):
                apply_pd()
                mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.monotonic() - start
            time.sleep(max(0, steps_per_frame * model.opt.timestep - elapsed))


if __name__ == "__main__":
    main()
