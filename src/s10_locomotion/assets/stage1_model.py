"""1단계 v2 전용 충돌 모델. 원본 URDF와 0단계 USD는 변경하지 않습니다."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from functools import lru_cache

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from .paths import MODEL_ROOT, URDF_PATH, USD_PATH

STAGE1_USD_PATH = MODEL_ROOT / "stage1_v2" / "s10.usd"


def nominal_joint_positions():
    return {
        f"{leg}_{joint}_joint": value
        for leg in ("fl", "fr", "hl", "hr")
        for joint, value in (
            ("hipx", 0.0),
            ("hipy", -0.5 if leg.startswith("f") else 0.5),
            ("knee", 1.0 if leg.startswith("f") else -1.0),
            ("wheel", 0.0),
        )
    }


def _origin(element):
    transform = np.eye(4)
    if element is not None:
        transform[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return transform


def nominal_collision_overlaps(urdf_path=URDF_PATH):
    """정지 d 자세의 비인접 충돌 형상을 검사합니다. 물리 엔진을 실행하지 않습니다.

    원통은 외접 64각기둥으로 보수적으로 근사하고 볼록 반공간 교차를 풉니다.
    관절로 직접 연결된 두 링크만 제외하며 서로 다른 다리는 제외하지 않습니다.
    이 검사는 기본 자세에 한정됩니다. 움직임 중 접촉은 물리 엔진의 역할입니다.
    """
    root = ET.parse(urdf_path).getroot()
    poses = {"base_link": np.eye(4)}
    adjacent = set()
    joints = list(root.findall("joint"))
    q = nominal_joint_positions()
    while joints:
        remaining = []
        for joint in joints:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent not in poses:
                remaining.append(joint)
                continue
            motion = np.eye(4)
            if joint.get("type") != "fixed":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                motion[:3, :3] = Rotation.from_rotvec(axis * q[joint.get("name")]).as_matrix()
            poses[child] = poses[parent] @ _origin(joint.find("origin")) @ motion
            adjacent.add(frozenset((parent, child)))
        if len(remaining) == len(joints):
            raise ValueError("URDF 링크 트리를 해석할 수 없습니다.")
        joints = remaining
    shapes = []
    for link in root.findall("link"):
        name = link.get("name")
        for collision in link.findall("collision"):
            transform = poses[name] @ _origin(collision.find("origin"))
            geometry = collision.find("geometry")
            box, cylinder = geometry.find("box"), geometry.find("cylinder")
            if box is not None:
                normals = np.vstack((np.eye(3), -np.eye(3)))
                half = np.fromstring(box.get("size"), sep=" ") / 2
                bounds = np.concatenate((half, half))
            elif cylinder is not None:
                angles = np.arange(64) * (2 * math.pi / 64)
                normals = np.vstack(
                    (np.column_stack((np.cos(angles), np.sin(angles), np.zeros(64))), [0, 0, 1], [0, 0, -1])
                )
                bounds = np.concatenate(
                    (np.full(64, float(cylinder.get("radius"))), np.full(2, float(cylinder.get("length")) / 2))
                )
            else:
                raise ValueError(f"검사하지 않은 충돌 형상: {name}")
            normals = normals @ transform[:3, :3].T
            bounds = bounds + normals @ transform[:3, 3]
            shapes.append((name, normals, bounds))
    overlaps = {}
    for first, second in itertools.combinations(shapes, 2):
        pair = frozenset((first[0], second[0]))
        if first[0] == second[0] or pair in adjacent:
            continue
        normals = np.vstack((first[1], second[1]))
        bounds = np.concatenate((first[2], second[2]))
        result = linprog(
            [0, 0, 0, -1],
            A_ub=np.column_stack((normals, np.ones(len(normals)))),
            b_ub=bounds,
            bounds=[(None, None)] * 3 + [(0, None)],
            method="highs",
        )
        if result.success and result.x[3] > 1e-5:
            key = " / ".join(sorted(pair))
            overlaps[key] = max(overlaps.get(key, 0.0), float(result.x[3]))
    return overlaps


def prepare_stage1_model(output=STAGE1_USD_PATH):
    """원본 치수의 원통을 복원하고 자기 충돌과 인접 링크 제외를 기록합니다."""
    output = Path(output)
    manifest_path = output.with_suffix(".json")
    source_hash = hashlib.sha256(USD_PATH.read_bytes()).hexdigest()
    if output.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_sha256"] != source_hash:
            raise ValueError("원본 USD가 달라졌습니다. 기존 v2 모델을 덮어쓰지 않습니다.")
        if manifest["usd_sha256"] != hashlib.sha256(output.read_bytes()).hexdigest():
            raise ValueError("v2 모델의 해시가 다릅니다. 기존 결과를 덮어쓰지 않습니다.")
        return manifest
    overlaps = nominal_collision_overlaps()
    if overlaps:
        raise ValueError(f"기본 자세에서 비인접 충돌 형상 겹침: {overlaps}")
    stage = Usd.Stage.Open(str(USD_PATH))
    # 메모리 stage에서만 수정하고 별도 파일에 내보냅니다.
    stage = Usd.Stage.Open(stage.Flatten())
    cylinders, adjacent_pairs = 0, []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Capsule) and prim.HasAPI(UsdPhysics.CollisionAPI):
            capsule = UsdGeom.Capsule(prim)
            height, radius, axis = (
                capsule.GetHeightAttr().Get(),
                capsule.GetRadiusAttr().Get(),
                capsule.GetAxisAttr().Get(),
            )
            prim.SetTypeName("Cylinder")
            half = [radius, radius, radius]
            half["XYZ".index(str(axis))] = height / 2
            UsdGeom.Cylinder(prim).GetExtentAttr().Set(
                Vt.Vec3fArray([Gf.Vec3f(*(-value for value in half)), Gf.Vec3f(*half)])
            )
            cylinders += 1
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(True)
            prim.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(True)
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if parents and children:
                parent = stage.GetPrimAtPath(parents[0])
                UsdPhysics.FilteredPairsAPI.Apply(parent).CreateFilteredPairsRel().AddTarget(children[0])
                adjacent_pairs.append([str(parents[0]), str(children[0])])
    if cylinders != 18:
        raise ValueError(f"예상하지 않은 원통 개수: {cylinders}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(output))
    manifest = {
        "revision": 2,
        "source_sha256": source_hash,
        "usd_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "cylinder_count": cylinders,
        "adjacent_pairs": adjacent_pairs,
        "nominal_nonadjacent_overlaps": overlaps,
        "wheel_width_m": 0.037,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


@lru_cache(maxsize=4)
def nominal_wheel_xy(urdf_path=URDF_PATH):
    """원본 URDF의 base_link 기준 기본 d 자세 바퀴 링크 원점 XY [m], FL/FR/HL/HR."""
    root = ET.parse(urdf_path).getroot()
    poses = {"base_link": np.eye(4)}
    joints = list(root.findall("joint"))
    q = nominal_joint_positions()
    while joints:
        remaining = []
        for joint in joints:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent not in poses:
                remaining.append(joint)
                continue
            motion = np.eye(4)
            if joint.get("type") != "fixed":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                motion[:3, :3] = Rotation.from_rotvec(axis * q[joint.get("name")]).as_matrix()
            poses[child] = poses[parent] @ _origin(joint.find("origin")) @ motion
        if len(remaining) == len(joints):
            raise ValueError("URDF 링크 트리를 해석할 수 없습니다.")
        joints = remaining
    return tuple(tuple(float(v) for v in poses[f"{leg}_wheel"][:2, 3]) for leg in ("fl", "fr", "hl", "hr"))
