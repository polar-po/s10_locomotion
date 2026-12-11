"""시뮬레이션 없이 원본 URDF를 변환하고 구형 importer의 캡슐 치수를 보존합니다."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

from s10_locomotion.assets.paths import ASSETS_DIR, CONVERTED_DIR, MODEL_ROOT, URDF_PATH, USD_PATH


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_collision_cylinders(stage):
    """구형 addCapsule과 동일하게 height=URDF length, radius=URDF radius를 유지합니다."""
    converted = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Cylinder) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        cylinder = UsdGeom.Cylinder(prim)
        height, radius, axis = (
            cylinder.GetHeightAttr().Get(),
            cylinder.GetRadiusAttr().Get(),
            cylinder.GetAxisAttr().Get(),
        )
        prim.SetTypeName("Capsule")
        capsule = UsdGeom.Capsule(prim)
        half = [radius, radius, radius]
        half["XYZ".index(str(axis))] += height / 2
        capsule.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*(-v for v in half)), Gf.Vec3f(*half)]))
        converted.append({"prim": str(prim.GetPath()), "height": height, "radius": radius, "axis": str(axis)})
    return converted


def validate(stage):
    urdf = ET.parse(URDF_PATH).getroot()
    expected_joints = {j.attrib["name"] for j in urdf.findall("joint") if j.attrib["type"] != "fixed"}
    joints = {p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    if joints != expected_joints:
        raise ValueError(f"관절 불일치: missing={expected_joints - joints}, extra={joints - expected_joints}")
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    expected_colliders = urdf.findall("link/collision")
    if len(colliders) != len(expected_colliders):
        raise ValueError(f"충돌 형상 수 불일치: {len(colliders)} != {len(expected_colliders)}")
    expected_capsules = len(urdf.findall("link/collision/geometry/cylinder"))
    if sum(p.IsA(UsdGeom.Capsule) for p in colliders) != expected_capsules:
        raise ValueError("원통→캡슐 변환 수가 원본 URDF와 다릅니다.")
    return {"joint_count": len(joints), "collider_count": len(colliders), "capsule_count": expected_capsules}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="기존 결과의 해시와 구조만 확인")
    args = parser.parse_args()
    manifest = json.loads((ASSETS_DIR / "model_manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        if sha256(MODEL_ROOT / relative) != expected["sha256"]:
            raise ValueError(f"원본 해시 불일치: {relative}")
    report_path = CONVERTED_DIR / "manifest.json"
    if USD_PATH.exists():
        report = json.loads(report_path.read_text())
        if report["source_commit"] != manifest["commit"] or report["source_urdf_sha256"] != sha256(URDF_PATH):
            raise ValueError("기존 USD의 원본 버전이 현재 manifest와 다릅니다. 결과를 덮어쓰지 않습니다.")
        for relative, expected in report["files"].items():
            if sha256(CONVERTED_DIR / relative) != expected:
                raise ValueError(f"변환 파일 해시 불일치: {relative}")
        print(json.dumps(validate(Usd.Stage.Open(str(USD_PATH))), ensure_ascii=False))
        return
    if args.check:
        raise FileNotFoundError("먼저 uv run python scripts/prepare_assets.py를 실행하세요.")
    # 원본·이전 결과를 덮어쓰지 않습니다. 중간 실패 폴더도 자동 삭제하지 않습니다.
    CONVERTED_DIR.mkdir(parents=True, exist_ok=False)
    cfg = UrdfConverterCfg(
        asset_path=str(URDF_PATH),
        usd_dir=str(CONVERTED_DIR / "imported"),
        fix_base=False,
        merge_fixed_joints=False,
        replace_cylinders_with_capsules=False,  # importer 3.0은 무시하므로 아래에서 직접 보존
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
        run_asset_transformer=False,
    )
    converter = UrdfConverter(cfg)
    stage = Usd.Stage.Open(converter.usd_path)
    # flatten 후 별도의 프로젝트 USD에 기록합니다. importer 출력과 원본은 유지합니다.
    flat = stage.Flatten()
    flat.Export(str(USD_PATH))
    stage = Usd.Stage.Open(str(USD_PATH))
    capsules = replace_collision_cylinders(stage)
    structure = validate(stage)
    stage.GetRootLayer().Save()
    report = {
        "source_commit": manifest["commit"],
        "source_urdf_sha256": sha256(URDF_PATH),
        "legacy_importer_commit": "9908f0341ee4c375a94d594c4eeb318dea3f4cf2",
        "capsules": capsules,
        **structure,
        "files": {
            str(p.relative_to(CONVERTED_DIR)): sha256(p) for p in sorted(CONVERTED_DIR.rglob("*")) if p.is_file()
        },
    }
    with report_path.open("x") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
    print(json.dumps({"usd": str(USD_PATH), **structure}, ensure_ascii=False))


if __name__ == "__main__":
    main()
