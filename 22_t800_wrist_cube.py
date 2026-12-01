"""在 T800 的 WASD 行走场景中，用右手的拇指、食指和中指握住木块。"""
from importlib import import_module
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np
import yaml

wasd = import_module("20_t800_wasd_walk")
CUBE_HALF = 0.04  # 边长 8 cm
# 弧度，按各指从掌根到指尖的关节排列。
FINGER_POSE = {
    "J34_THUMB_BASE_R": 1.4482, "J35_THUMB_MID_R": 0.0, "J36_THUMB_TIP_R": 0.6274,
    "J37_INDEX_BASE_R": 0.0173, "J38_INDEX_TIP_R": 1.0068,
    "J39_MIDDLE_BASE_R": 0.0659, "J40_MIDDLE_TIP_R": 1.2077,
}


def add_right_hand(spec):
    # 标准版的拳头和前臂共用一个网格。只在当前场景中装配 SDK 的 T800 Pro 右手。
    pro = wasd.ASSETS / "resource/robot/t800pro"
    forearm = "LINK_ELBOW_YAW_R"
    spec.mesh(forearm).file = str(pro / "meshes" / f"{forearm}.obj")
    spec.texture(forearm).file = str(pro / "texture" / f"{forearm}.png")
    wrist = spec.body("LINK_WRIST_END_R")
    spec.delete(wrist.geoms[0])  # 旧拳头的碰撞球

    links = ET.parse(pro / "xml/serial_links.xml")
    hand = links.find(".//body[@name='LINK_WRIST_PITCH_R']")
    palm = hand.find("body[@name='LINK_WRIST_ROLL_R']")
    # 两个模型的腕部原点都以右前臂为参考。
    offset = np.fromstring(hand.get("pos"), sep=" ") - wrist.pos
    hand.set("pos", " ".join(map(str, offset)))
    for link in (hand, palm):
        link.remove(link.find("joint"))  # 行走时保持中立腕姿
    palm.remove(palm.find("geom[@type='sphere']"))

    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    assets = ET.SubElement(root, "asset")
    for geom in hand.iter("geom"):
        name = geom.get("mesh")
        ET.SubElement(assets, "mesh", name=name, file=str(pro / "meshes" / f"{name}.obj"))
        ET.SubElement(assets, "texture", type="2d", name=name,
                      file=str(pro / "texture" / f"{name}.png"))
        ET.SubElement(assets, "material", name=geom.get("material"), texture=name)
        # 直接用同一手指网格生成与木块的接触，避免指尖外观与接触位置错开。
        geom.attrib.update(name=name, contype="2", conaffinity="0", friction="1.2 0.005 0.0001",
                           priority="1", solref="0.006 1", solimp="0.95 0.99 0.001 0.5 2")
    for joint in hand.iter("joint"):
        angle = FINGER_POSE[joint.get("name")]
        joint.attrib.update(stiffness="3", damping="0.06", springref=str(angle + 0.18))
    # 8 cm 木块在掌心坐标系中的初始位姿：拇指贴一面，食指和中指弯向对面。
    ET.SubElement(palm, "site", name="grasp_center", pos="0.031734 0.071718 -0.112049",
                  quat="0.957706 -0.287154 -0.004647 -0.017909", size="0.001", group="3")
    ET.SubElement(root, "worldbody").append(hand)
    hand_spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.attach(hand_spec, frame=wrist.add_frame(), prefix="hand_")


def build_scene():
    spec = mujoco.MjSpec.from_file(str(wasd.ASSETS / "resource/t800.xml"))
    # 无滑移迭代抑制持续夹持时接触求解器产生的缓慢滑移。
    spec.option.noslip_iterations = 5
    add_right_hand(spec)
    cube = spec.worldbody.add_body(name="red_wood_cube")
    cube.add_freejoint(name="cube_free")
    cube.add_geom(
        name="red_wood_cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF] * 3,
        rgba=[1, 0, 0, 1],
        density=600,
        conaffinity=3,  # 与手部网格和地面都能接触
    )
    return spec.compile()


def initial_grasp(model):
    data = mujoco.MjData(model)
    # 使用行走策略的起始姿态计算指间位置，避免第一步摆臂时撞开木块。
    cfg = yaml.safe_load((wasd.CONFIG / "rl_walking_example/default.yaml").read_text())
    joints = model.actuator_trnid[:, 0]
    data.qpos[model.jnt_qposadr[joints]] = np.concatenate(cfg["default_joint_q"])
    for name, angle in FINGER_POSE.items():
        data.joint(f"hand_{name}").qpos[0] = angle
    mujoco.mj_kinematics(model, data)
    center = data.site("hand_grasp_center")
    pose = data.joint("cube_free").qpos
    pose[:3] = center.xpos
    mujoco.mju_mat2Quat(pose[3:], center.xmat)
    mujoco.mj_forward(model, data)
    return data


if __name__ == "__main__":
    model = build_scene()
    data = initial_grasp(model)
    keyboard = wasd.KeyboardCommand()
    controller = wasd.walk(model, data, keyboard)
    wasd.reserve_movement_keys()
    print("右手抓着红色木块。点击仿真画面后，W/S 前进后退，A/D 左右平移，空格停车。")
    with mujoco.viewer.launch_passive(model, data, key_callback=keyboard.on_key) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("LINK_BASE").id
            viewer.cam.azimuth = 115  # 从机器人右侧观察右手
            viewer.cam.distance = 3.5
        while viewer.is_running():
            start = time.monotonic()
            sim_start = data.time
            next(controller)
            viewer.sync()
            time.sleep(max(0, (data.time - sim_start) - (time.monotonic() - start)))
