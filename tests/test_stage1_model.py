"""새 USD의 형상·충돌 필터와 관성 유효성을 물리 step 없이 검사합니다."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab.managers import EventTermCfg, SceneEntityCfg

from s10_locomotion.assets.paths import USD_PATH
from s10_locomotion.assets.stage1_model import STAGE1_USD_PATH, nominal_collision_overlaps, prepare_stage1_model
from s10_locomotion.tasks.locomotion.config.s10.events import PhysicalInertiaRandomization, physical_inertia


def test_nominal_pose_has_no_nonadjacent_collision_overlap():
    assert nominal_collision_overlaps() == {}


def test_v2_model_keeps_original_dimensions_and_excludes_only_connected_bodies(tmp_path):
    output = tmp_path / "s10.usd"
    manifest = prepare_stage1_model(output)
    assert manifest["cylinder_count"] == 18
    stage = Usd.Stage.Open(str(output))
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(colliders) == 27
    wheels = [p for p in colliders if "wheel" in str(p.GetPath())]
    assert len(wheels) == 4
    for prim in wheels:
        assert prim.IsA(UsdGeom.Cylinder)
        assert UsdGeom.Cylinder(prim).GetHeightAttr().Get() == pytest.approx(0.037)
        assert UsdGeom.Cylinder(prim).GetRadiusAttr().Get() == pytest.approx(0.081)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            assert prim.GetAttribute("newton:selfCollisionEnabled").Get() is True
    assert len(manifest["adjacent_pairs"]) == 16
    assert not any("fl_wheel" in a and "fr_wheel" in b for a, b in manifest["adjacent_pairs"])
    original = Usd.Stage.Open(str(USD_PATH))
    assert sum(p.IsA(UsdGeom.Capsule) for p in original.Traverse()) == 18
    assert prepare_stage1_model(output) == manifest  # 다시 생성하지 않고 기존 파일을 검사합니다.


def test_newton_parser_really_keeps_wheel_to_wheel_collision_enabled():
    import newton

    if not STAGE1_USD_PATH.exists():
        pytest.skip("scripts/prepare_stage1_assets.py로 모델 준비가 필요합니다.")
    builder = newton.ModelBuilder()
    builder.add_usd(Usd.Stage.Open(str(STAGE1_USD_PATH)), load_visual_shapes=False)
    # finalize/solver/step 없이 실제 importer가 만든 형상 쌍만 확인합니다.
    labels = [str(label) for label in builder.shape_label]
    wheel_ids = [
        next(i for i, label in enumerate(labels) if label.endswith(f"/{leg}_wheel/cylinder"))
        for leg in ("fl", "fr", "hl", "hr")
    ]
    filtered = {tuple(sorted(pair)) for pair in builder.shape_collision_filter_pairs}
    for i, a in enumerate(wheel_ids):
        for b in wheel_ids[i + 1 :]:
            assert tuple(sorted((a, b))) not in filtered
    # 바퀴뿐 아니라 서로 다른 다리의 상·하부 링크도 충돌 후보여야 합니다.
    leg_shapes = {
        i: label.rsplit("/", 2)[-2].split("_")[0]
        for i, label in enumerate(labels)
        if label.rsplit("/", 2)[-2].split("_")[0] in {"fl", "fr", "hl", "hr"}
    }
    cross_leg_pairs = [
        (a, b) for a, leg_a in leg_shapes.items() for b, leg_b in leg_shapes.items() if a < b and leg_a != leg_b
    ]
    assert len(cross_leg_pairs) >= 100
    assert all(pair not in filtered for pair in cross_leg_pairs)
    names = [
        str(label).rsplit("/", 1)[-1]
        for label, size in zip(builder.joint_label, builder.joint_dof_dim, strict=True)
        if sum(size) == 1
    ]
    assert names.index("fl_wheel_joint") == 3
    assert names.index("fr_hipx_joint") == 4


def test_inertia_randomization_preserves_physical_principal_moments():
    baseline = torch.diag(torch.tensor([0.004452, 0.004452, 0.000394])).flatten().repeat(2, 3, 1)
    factors = torch.tensor([0.85, 1.15, 0.85]).expand(2, 3, 3)
    result = physical_inertia(baseline, factors).reshape(2, 3, 3, 3)
    values = torch.linalg.eigvalsh(result)
    assert (values > 0).all()
    assert (values[..., 2] <= values[..., 0] + values[..., 1] + 1e-8).all()
    reference = torch.linalg.eigvalsh(baseline.reshape(2, 3, 3, 3))
    assert (values >= reference * 0.85 - 1e-8).all()
    assert (values <= reference * 1.15 + 1e-8).all()
    with pytest.raises(ValueError, match="삼각"):
        physical_inertia(torch.diag(torch.tensor([1.0, 1.0, 10.0])).flatten().reshape(1, 1, 9), torch.ones(1, 1, 3))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inertia_eigh_is_bounded_at_full_environment_count(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA가 없는 환경에서는 CPU로 분할만 검사합니다.")
    baseline = torch.diag(torch.tensor([0.004452, 0.004452, 0.000394], device=device)).flatten()
    baseline = baseline.repeat(4096, 17, 1)
    factors = torch.ones(4096, 17, 3, device=device)
    original_eigh = torch.linalg.eigh
    batches = []

    def bounded_eigh(matrix):
        assert matrix.device == baseline.device
        assert matrix.ndim == 3 and len(matrix) <= 256
        batches.append(len(matrix))
        return original_eigh(matrix)

    monkeypatch.setattr(torch.linalg, "eigh", bounded_eigh)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    actual = physical_inertia(baseline, factors)
    assert actual.device == baseline.device
    assert sum(batches) == 4096 * 17
    torch.testing.assert_close(actual, baseline)
    if device == "cuda":
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() - before < 512 * 1024**2


def test_inertia_chunk_boundaries_preserve_per_body_randomization():
    # 256으로 나누어떨어지지 않는 크기, 비대각 관성, 몸체별 서로 다른 배율입니다.
    count = 513
    inertia = torch.tensor([[0.005, 0.0001, 0.0], [0.0001, 0.006, 0.0002], [0.0, 0.0002, 0.007]])
    baseline = inertia.flatten().repeat(count, 1)
    factors = torch.linspace(0.85, 1.15, count * 3).reshape(count, 3)
    batched = physical_inertia(baseline, factors)
    for index in (0, 255, 256, 511, 512):
        individual = physical_inertia(baseline[index], factors[index])
        torch.testing.assert_close(batched[index], individual)


def test_inertia_event_uses_current_mass_recomputed_baseline():
    inertia = torch.eye(3).flatten().repeat(3, 2, 1)
    result = {}
    asset = SimpleNamespace(
        device="cpu",
        data=SimpleNamespace(body_inertia=SimpleNamespace(torch=inertia)),
        set_inertias_index=lambda **values: result.update(values),
    )
    env = SimpleNamespace(num_envs=3, device="cpu", scene={"robot": asset})
    entity = SceneEntityCfg("robot")
    cfg = EventTermCfg(func=PhysicalInertiaRandomization, mode="startup", params={"asset_cfg": entity})
    event = PhysicalInertiaRandomization(cfg, env)
    inertia.mul_(3)  # 질량 이벤트가 관성을 재계산한 뒤의 값이 기준이어야 합니다.
    event(env, torch.tensor([1]), entity, (1.0, 1.0))
    np.testing.assert_allclose(result["inertias"].numpy(), torch.eye(3).flatten().repeat(1, 2, 1).numpy() * 3)
