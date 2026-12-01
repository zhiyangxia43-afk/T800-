"""T800 MNN 前进行走，每 100 ms 仿真时间打印位姿、推理和 PD 日志。"""
import time
from pathlib import Path

import MNN
import mujoco
import mujoco.viewer
import numpy as np
import yaml

ASSETS = Path(__file__).resolve().parent / "engineai_robotics_native_sdk/assets"
CONFIG = ASSETS / "config/t800"
FORWARD_SPEED = 0.5  # 目标前进速度，单位 m/s
LOG_PERIOD = 0.1     # 仿真秒


def format_pose(pose):
    """浮动基座的 qpos 为世界坐标 xyz 和四元数 wxyz，RPY 使用 ZYX 分解。"""
    rotation = np.empty((3, 3))
    mujoco.mju_quat2Mat(rotation.ravel(), pose[3:7])
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2]))
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    x, y, z = pose[:3]
    r, p, y_deg = np.rad2deg([roll, pitch, yaw])
    return (f"pos_world(m)=[{x:.4f}, {y:.4f}, {z:.4f}]  "
            f"rpy(deg)=[{r:.2f}, {p:.2f}, {y_deg:.2f}]")


def log_joints(names, active, action, target, position, velocity, torque, ctrl):
    action_by_joint = dict(zip(active, action))
    print("PD 角度 rad，角速度 rad/s，力矩 N·m；* 表示力矩被限幅")
    print(f"{'Joint':<22} {'action':>8} {'q_ref':>8} {'q':>8} {'error':>8} "
          f"{'dq':>8} {'tau_PD':>9} {'ctrl':>9}")
    for i, name in enumerate(names):
        a = f"{action_by_joint[i]:.3f}" if i in action_by_joint else "-"
        clipped = "*" if torque[i] != ctrl[i] else ""
        print(f"{name:<22} {a:>8} {target[i]:8.3f} {position[i]:8.3f} "
              f"{target[i] - position[i]:8.3f} {velocity[i]:8.3f} "
              f"{torque[i]:9.3f} {ctrl[i]:9.3f}{clipped}")


def walk(model, data):
    """每次推进一个策略周期，供查看器刷新画面。"""
    cfg = yaml.safe_load((CONFIG / "rl_walking_example/default.yaml").read_text())
    net = MNN.Interpreter(str(CONFIG / cfg["policy_file"]))
    session = net.createSession({"backend": "CPU", "numThread": 1})
    net_input = net.getSessionInput(session)
    net_output = net.getSessionOutput(session)

    # 25 个电机按 SDK 的肢体顺序排列，策略只输出其中 22 个关节的动作。
    joints = model.actuator_trnid[:, 0]
    qpos, qvel = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    joint_names = [model.joint(j).name for j in joints]
    active = [joint_names.index(name) for name in cfg["active_joint_names"]]
    rest = np.concatenate(cfg["default_joint_q"])
    kp, kd = np.concatenate(cfg["joint_kp"]), np.concatenate(cfg["joint_kd"])
    scale = np.concatenate(cfg["action_scale"])
    data.qpos[qpos] = rest
    mujoco.mj_forward(model, data)

    history = np.zeros((cfg["num_include_obs_steps"], cfg["num_observations"]), dtype=np.float32)
    action = np.zeros(len(active))
    command = [FORWARD_SPEED * cfg["observation_scale_linear_vel"], 0, 0]
    steps = round(cfg["control_dt"] / model.opt.timestep)
    base_joint = model.body("LINK_BASE").jntadr[0]
    base_qpos = model.jnt_qposadr[base_joint]
    next_log = 0.0
    print(f"MNN {Path(cfg['policy_file']).name}  input={net_input.getShape()}  "
          f"output={net_output.getShape()}  策略周期={cfg['control_dt'] * 1000:g} ms  "
          f"PD 周期={model.opt.timestep * 1000:g} ms")
    while True:
        # 1. 一帧观测：关节角偏差、角速度、上次动作、IMU 角速度、机身坐标系中的重力方向。
        rotation = data.site("imu").xmat.reshape(3, 3)
        gravity = -rotation[2]
        obs = np.concatenate((
            (data.qpos[qpos] - rest)[active] * cfg["observation_scale_dof_pos"],
            data.qvel[qvel][active] * cfg["observation_scale_dof_vel"], action,
            data.sensor("imu_angular_velocity").data * cfg["observation_scale_angular_vel"],
            gravity * cfg["observation_scale_quat"],
        ))
        obs = np.clip(obs, -cfg["observation_clip"], cfg["observation_clip"])
        if data.time == 0:
            history[:] = obs
        else:
            history[:-1] = history[1:]
            history[-1] = obs

        # 2. 每 10 ms 推理一次：15 帧从旧到新展开，末尾追加前进、侧移、转向指令。
        # 根据偏航角轻微修正转向，使机器人沿初始朝向（世界 +X）前进。
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        command[2] = np.clip(-1.5 * heading, -0.5, 0.5) * cfg["observation_scale_angular_vel"]
        inputs = np.concatenate((history.ravel(), command)).astype(np.float32)
        tensor = MNN.Tensor(net_input.getShape(), MNN.Halide_Type_Float, inputs,
                            MNN.Tensor_DimensionType_Caffe)
        net_input.copyFrom(tensor)
        start_ns = time.perf_counter_ns()
        net.runSession(session)
        inference_ms = (time.perf_counter_ns() - start_ns) / 1e6
        action = np.clip(net_output.getNumpyData().ravel(), -cfg["action_clip"], cfg["action_clip"])
        target = rest.copy()
        target[active] += scale * action

        # 3. 每 2 ms 用 PD 跟踪目标角度；腰和头保持默认角度。
        for substep in range(steps):
            position, velocity = data.qpos[qpos], data.qvel[qvel]
            torque = kp * (target - position) - kd * velocity
            data.ctrl[:] = np.clip(torque, *model.actuator_ctrlrange.T)
            # 推理后、首个物理步前采样，位姿、目标和力矩对应同一时刻。
            if substep == 0 and data.time + 1e-9 >= next_log:
                print(f"\n[t={data.time:.3f} s] {format_pose(data.qpos[base_qpos:base_qpos + 7])}")
                print(f"MNN 推理={inference_ms:.3f} ms  vx_cmd={FORWARD_SPEED:.2f} m/s  "
                      f"yaw_rate_cmd={command[2] / cfg['observation_scale_angular_vel']:.3f} rad/s  "
                      f"action=[{action.min():.3f}, {action.max():.3f}] (min, max)")
                log_joints(joint_names, active, action, target, position, velocity, torque, data.ctrl)
                next_log += LOG_PERIOD
            mujoco.mj_step(model, data)
        yield


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "resource/t800.xml"))
    data = mujoco.MjData(model)
    controller = walk(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("LINK_BASE").id
            viewer.cam.distance = 3.5
        while viewer.is_running():
            start = time.monotonic()
            sim_start = data.time
            next(controller)
            viewer.sync()
            time.sleep(max(0, (data.time - sim_start) - (time.monotonic() - start)))
