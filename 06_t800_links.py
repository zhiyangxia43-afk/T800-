from pathlib import Path

import mujoco
import numpy as np


def link_dimensions(model, link_id):
    """计算连杆自身几何沿局部 X、Y、Z 轴的包围盒尺寸（米）。"""
    geom_ids = np.flatnonzero(model.geom_bodyid == link_id)
    # T800 的外观使用网格；双脚和双腕末端只有碰撞几何。
    meshes = [g for g in geom_ids if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    bounds = []
    for g in meshes or geom_ids:
        rotation = np.empty((3, 3))
        mujoco.mju_quat2Mat(rotation.ravel(), model.geom_quat[g])
        position = model.geom_pos[g]
        kind = model.geom_type[g]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh_id]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh_id]]
            points = vertices @ rotation.T + position
            bounds.extend([points.min(axis=0), points.max(axis=0)])
        else:
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                half_extent = np.abs(rotation) @ model.geom_size[g]
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                half_extent = model.geom_size[g, 0]
            else:
                raise ValueError(f"不支持的碰撞几何类型：{kind}")
            bounds.extend([position - half_extent, position + half_extent])
    return np.ptp(bounds, axis=0), "外观" if meshes else "碰撞"


xml_path = Path(__file__).resolve().parent / "engineai_robotics_native_sdk/assets/resource/t800.xml"
model = mujoco.MjModel.from_xml_path(str(xml_path))

# LINK_BASE 和它的所有子部件都属于 T800。
base_id = model.body("LINK_BASE").id
link_ids = [i for i in range(model.nbody) if model.body_rootid[i] == base_id]

print(f"T800 共有 {len(link_ids)} 个连杆")
print(f"{'ID':>2}  {'Link':<24}  {'Parent':<24}  {'Mass (kg)':>10}  尺寸 X × Y × Z (m)       依据")
for link_id in link_ids:
    name = model.body(link_id).name
    parent = model.body(model.body_parentid[link_id]).name
    mass = model.body_mass[link_id]
    (x, y, z), source = link_dimensions(model, link_id)
    print(f"{link_id:2d}  {name:<24}  {parent:<24}  {mass:10.6f}  "
          f"{x:.4f} × {y:.4f} × {z:.4f}  {source}")
