"""在 MuJoCo 窗口中按 W/S 前进后退，A/D 左右平移，空格停车。"""
import ctypes
import time
from pathlib import Path

import MNN
import mujoco
import mujoco.viewer
import numpy as np
import yaml

ASSETS = Path(__file__).resolve().parent / "assets"
CONFIG = ASSETS / "config/t800"


class KeyboardCommand:
    # 机身坐标系速度 (vx, vy)，单位 m/s。一次按键持续生效，直到切换方向或停车。
    bindings = {
        ord("W"): (0.5, 0.0),
        ord("S"): (-0.35, 0.0),
        ord("A"): (0.0, 0.3),
        ord("D"): (0.0, -0.3),
        ord(" "): (0.0, 0.0),
    }

    def __init__(self):
        self.velocity = (0.0, 0.0)

    def on_key(self, keycode):
        velocity = self.bindings.get(keycode)
        if velocity is not None and velocity != self.velocity:
            self.velocity = velocity
            print(f"目标速度：vx={velocity[0]:+.2f}, vy={velocity[1]:+.2f} m/s", flush=True)


def reserve_movement_keys():
    # Linux 版 MuJoCo 在创建工具面板时，从这两张 C API 表读取显示选项的快捷键。
    # 各行依次是选项名、默认值、快捷键；只清除本进程中与移动键冲突的快捷键。
    lib_path = Path(mujoco.__file__).parent / f"libmujoco.so.{mujoco.mj_versionString()}"
    lib = ctypes.CDLL(str(lib_path))
    for name in ("mjVISSTRING", "mjRNDSTRING"):
        table_type = (ctypes.c_char_p * 3) * len(getattr(mujoco, name))
        for row in table_type.in_dll(lib, name):
            shortcut = row[2]
            if shortcut and len(shortcut) == 1 and shortcut[0] in KeyboardCommand.bindings:
                row[2] = b""


def walk(model, data, keyboard):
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
    velocity = np.zeros(2)
    steps = round(cfg["control_dt"] / model.opt.timestep)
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
        # 平滑切换目标速度，同时用偏航反馈保持初始朝向。
        max_change = 1.0 * cfg["control_dt"]  # 每个策略周期允许的速度变化，按 1 m/s² 计算
        velocity += np.clip(keyboard.velocity - velocity, -max_change, max_change)
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        vx, vy = velocity * cfg["observation_scale_linear_vel"]
        yaw_rate = np.clip(-1.5 * heading, -0.5, 0.5) * cfg["observation_scale_angular_vel"]
        command = [vx, vy, yaw_rate]
        inputs = np.concatenate((history.ravel(), command)).astype(np.float32)
        tensor = MNN.Tensor(net_input.getShape(), MNN.Halide_Type_Float, inputs,
                            MNN.Tensor_DimensionType_Caffe)
        net_input.copyFrom(tensor)
        net.runSession(session)
        action = np.clip(net_output.getNumpyData().ravel(), -cfg["action_clip"], cfg["action_clip"])
        target = rest.copy()
        target[active] += scale * action

        # 3. 每 2 ms 用 PD 跟踪目标角度；腰和头保持默认角度。
        for _ in range(steps):
            torque = kp * (target - data.qpos[qpos]) - kd * data.qvel[qvel]
            data.ctrl[:] = np.clip(torque, *model.actuator_ctrlrange.T)
            mujoco.mj_step(model, data)
        yield


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "resource/t800.xml"))
    data = mujoco.MjData(model)
    keyboard = KeyboardCommand()
    controller = walk(model, data, keyboard)
    reserve_movement_keys()
    print("点击 MuJoCo 的机器人画面，按 W 前进、S 后退、A 左移、D 右移。"
          "按一次持续移动，空格停车。", flush=True)
    with mujoco.viewer.launch_passive(model, data, key_callback=keyboard.on_key) as viewer:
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
