"""USD만 읽어 모델 질량·관절·센서 경로를 확인합니다."""

import hashlib
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

from s10_locomotion.assets.paths import ASSETS_DIR, MODEL_ROOT, URDF_PATH, USD_PATH
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg import S10Stage1DriveEnvCfg


def test_model_source_hashes():
    manifest = json.loads((ASSETS_DIR / "model_manifest.json").read_text())
    if not URDF_PATH.is_file():
        pytest.skip("scripts/restore_assets.py로 모델 복원이 필요합니다.")
    for relative, info in manifest["files"].items():
        assert hashlib.sha256((MODEL_ROOT / relative).read_bytes()).hexdigest() == info["sha256"]


def test_converted_structure_masses_and_sensor_resolution():
    if not USD_PATH.is_file():
        pytest.skip("scripts/prepare_assets.py로 USD 생성이 필요합니다.")
    stage = Usd.Stage.Open(str(USD_PATH))
    urdf = ET.parse(URDF_PATH).getroot()
    links = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    assert len(links) == 17
    for link in urdf.findall("link"):
        mass = link.find("inertial/mass")
        if mass is None:  # IMU·라이다의 질량 없는 고정 프레임
            continue
        source_mass = float(mass.attrib["value"])
        mass_api = UsdPhysics.MassAPI(links[link.attrib["name"]])
        assert mass_api.GetMassAttr().Get() == pytest.approx(source_mass, rel=1e-6)
        origin = link.find("inertial/origin")
        assert [float(v) for v in origin.attrib["rpy"].split()] == [0, 0, 0]
        assert tuple(mass_api.GetCenterOfMassAttr().Get()) == pytest.approx(
            [float(v) for v in origin.attrib["xyz"].split()], abs=1e-6
        )
        inertia = link.find("inertial/inertia").attrib
        expected = np.array([[float(inertia[f"i{a}{b}" if a <= b else f"i{b}{a}"]) for b in "xyz"] for a in "xyz"])
        rotation = Gf.Rotation(Gf.Quatd(mass_api.GetPrincipalAxesAttr().Get()))
        basis = [np.array(rotation.TransformDir(axis)) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        reconstructed = sum(
            moment * np.outer(axis, axis)
            for moment, axis in zip(mass_api.GetDiagonalInertiaAttr().Get(), basis, strict=True)
        )
        # importer는 principal axes를 float32 quaternion으로 저장합니다.
        # 거의 0인 off-diagonal의 상대오차 대신 전체 관성 크기를 기준으로 비교합니다.
        np.testing.assert_allclose(reconstructed, expected, rtol=1e-4, atol=np.max(np.abs(expected)) * 2e-6)
    joints = {p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    assert joints == {j.attrib["name"] for j in urdf.findall("joint") if j.attrib["type"] != "fixed"}
    capsules = [p for p in stage.Traverse() if p.IsA(UsdGeom.Capsule) and p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(capsules) == 18
    dimensions = sorted(
        (float(c.attrib["length"]), float(c.attrib["radius"])) for c in urdf.findall("link/collision/geometry/cylinder")
    )
    converted = sorted(
        (UsdGeom.Capsule(p).GetHeightAttr().Get(), UsdGeom.Capsule(p).GetRadiusAttr().Get()) for p in capsules
    )
    for actual, expected in zip(converted, dimensions, strict=True):
        assert actual == pytest.approx(expected)
    cfg = S10Stage1DriveEnvCfg()
    contact_pattern = cfg.scene.contact_forces.prim_path.replace("{ENV_REGEX_NS}/Robot", "/S10")
    assert all(re.fullmatch(contact_pattern, str(p.GetPath())) for p in links.values())
    scanner_path = cfg.scene.height_scanner.prim_path.replace("{ENV_REGEX_NS}/Robot", "/S10")
    assert stage.GetPrimAtPath(scanner_path).HasAPI(UsdPhysics.RigidBodyAPI)
    _, assets, unresolved = UsdUtils.ComputeAllDependencies(str(USD_PATH))
    assert not assets and not unresolved
