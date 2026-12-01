"""在 T800 的 WASD 行走场景中，用 Python 添加一个边长 8 cm 的红色木块。"""
from importlib import import_module
import time

import mujoco
import mujoco.viewer

# 编号文件名以数字开头，通过 import_module 复用 20 的键盘和行走控制。
wasd = import_module("20_t800_wasd_walk")


def build_scene():
    spec = mujoco.MjSpec.from_file(str(wasd.ASSETS / "resource/t800.xml"))
    half_edge = 0.08 / 2  # MuJoCo 的 box.size 用三个方向的半长，单位为米。
    cube = spec.worldbody.add_body(name="red_wood_cube", pos=[0.8, 0.0, half_edge])
    cube.add_freejoint()
    cube.add_geom(
        name="red_wood_cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_edge] * 3,
        rgba=[1, 0, 0, 1],
        density=600,  # 示例木材密度，单位 kg/m³
    )
    return spec.compile()


if __name__ == "__main__":
    model = build_scene()
    data = mujoco.MjData(model)
    keyboard = wasd.KeyboardCommand()
    controller = wasd.walk(model, data, keyboard)
    wasd.reserve_movement_keys()
    print("红色木块在机器人正前方 0.8 m。点击仿真画面后，W/S 前进后退，A/D 左右平移，空格停车。")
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
