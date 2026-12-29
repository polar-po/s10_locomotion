"""Pure offline FK/ground estimator checks, without a simulator or a learned policy."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from s10_locomotion.assets.paths import URDF_PATH
from s10_locomotion.ground_plane import estimate_plane, wheel_geometry
from s10_locomotion.ground_plane_evaluation import (
    ALL_NOISE,
    SENSOR_NAMES,
    GateStats,
    confidence_masks,
    diagnose,
    first_settled,
    main,
    mesh_heights,
    paired_inputs,
    score_case,
    sensor_inputs,
)
from s10_locomotion.stop_recovery_cases import make_cases

pytestmark = pytest.mark.unit
Q = np.array([0, -0.5, 1, 0, -0.5, 1, 0, 0.5, -1, 0, 0.5, -1])


def test_fk_matches_urdf_non_symmetric():
    xml = ET.parse(URDF_PATH).getroot()
    q = Q + np.random.default_rng(124).uniform(-0.3, 0.3, 12)
    centers, axes = wheel_geometry(q)
    for i, leg in enumerate(("fl", "fr", "hl", "hr")):
        pos, rot = np.zeros(3), Rotation.identity()
        for j, name in enumerate(("hipx", "hipy", "knee", "wheel")):
            joint = xml.find(f"joint[@name='{leg}_{name}_joint']")
            pos += rot.apply(np.fromstring(joint.find("origin").get("xyz"), sep=" "))
            rot *= Rotation.from_euler("xyz", np.fromstring(joint.find("origin").get("rpy"), sep=" "))
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            if j < 3:
                rot *= Rotation.from_rotvec(axis * q[3 * i + j])
        np.testing.assert_allclose(centers[i], pos, atol=1e-10)
        np.testing.assert_allclose(axes[i], -rot.apply(axis), atol=1e-10)


def test_geometry_confidence_and_invalid():
    q = np.tile(Q, (4, 1))
    q[1, 2] += 0.6
    q[2, 0] = np.nan
    gravity = np.tile([0.0, 0.0, -1.0], (4, 1))
    gravity[-1] = 0
    plane = estimate_plane(q, gravity)
    assert plane.valid.tolist() == [True, True, False, False]
    assert plane.confidence[0] == pytest.approx(1) and plane.confidence[1] < 0.5
    assert not plane.confidence[2:].any()
    assert np.isnan(plane.normal_b[2:]).all() and np.isnan(plane.downhill_b[0]).all()
    assert plane.distance_m[0] == pytest.approx(0.36 * np.cos(0.5) + 0.081)
    normal = estimate_plane(Q, [np.sin(0.2), 0, -np.cos(0.2)])
    assert normal.slope_deg == pytest.approx(np.rad2deg(0.2))
    np.testing.assert_allclose(normal.downhill_b, [1, 0, 0], atol=1e-6)
    with pytest.raises(ValueError):
        estimate_plane(Q, gravity[0], gyro_b=[0, 0, 0])


def fixture():
    n = 30
    case = make_cases(["up15"], ["initial_stop"], 1)[0]
    trace = dict(
        valid=np.ones(n, bool),
        reset=np.zeros(n, bool),
        roll_pitch=np.tile([0.0, -np.deg2rad(15)], (n, 1)),
        leg_error=np.zeros((n, 12)),
        diagnostic_gyro=np.zeros((n, 3)),
        diagnostic_joint_velocity=np.zeros((n, 16)),
        diagnostic_yaw=np.zeros(n),
        diagnostic_wheel_center_body_m=np.tile(wheel_geometry(Q)[0], (n, 1, 1)),
        diagnostic_contact=np.ones((n, 4), bool),
        root_position=np.zeros((n, 3)),
        mode=np.full((n, 1), 2),
        diagnostic_full_holding=np.ones(n, bool),
    )
    return case, trace


def test_mesh_and_slope_scoring():
    case, t = fixture()
    xy = np.array([[0.14, -0.57], [-0.17, 0.23], [0.08, 0.09], [0.0, 0.0]])
    np.testing.assert_allclose(mesh_heights(case, xy), xy[:, 0] * np.tan(np.deg2rad(15)), atol=1e-12)
    assert np.isnan(mesh_heights(case, [[0, 5]])).all()
    rows = list(score_case(case, t, Q, 0.02, 0, 0.7))
    assert np.max(rows[0]["normal"]) < 1e-5 and rows[0]["delay"] == pytest.approx(0.2)
    t["diagnostic_contact"][:] = False
    r = list(score_case(case, t, Q, 0.02, 0, 0.7))[0]
    assert r["delay"] is None and r["poor_support"] == 30
    np.testing.assert_allclose(r["normal"], rows[0]["normal"])
    t["roll_pitch"] *= 0
    rough = make_cases(["rough3cm"], ["initial_stop"], 1)[0]
    r = list(score_case(rough, t, Q, 0.02, 0, 0.7))[0]
    assert np.isfinite(r["normal"]).all() and np.mean(r["normal"]) > 0
    assert first_settled(np.zeros(5), np.ones(5, bool), np.ones(5, bool), 0.02) is None


def write_fixture(tmp_path):
    case, t = fixture()
    batch = tmp_path / "batch_000"
    batch.mkdir(parents=True)
    nominal = dict(
        zip(
            [f"{leg}_{axis}_joint" for leg in ("fl", "fr", "hl", "hr") for axis in ("hipx", "hipy", "knee")],
            Q.tolist(),
            strict=True,
        )
    )
    meta = dict(cases=[case], policy_dt=0.02, control_contract={"nominal_joint_positions": nominal})
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    (batch / "summary.json").write_text(json.dumps([{"case": case}]))
    np.savez(batch / "trace.npz", **{k: v[:, None] for k, v in t.items()})
    return case, t


def test_offline_entrypoint_and_overwrite_protection(tmp_path):
    write_fixture(tmp_path)
    report = tmp_path / "test.md"
    argv = [str(tmp_path), "--output", str(report)]
    main(argv)
    assert "up15" in report.read_text() and "1/1" in report.read_text()
    with pytest.raises(FileExistsError):
        main(argv)


def test_paired_trials_keep_the_original_draw_for_each_sensor():
    case, t = fixture()
    seed = case["sample_seed"]
    clean = sensor_inputs(t, Q, 0, seed)
    noisy = sensor_inputs(t, Q, 0.8, seed)
    variants = dict(paired_inputs(t, Q, 0.8, seed))
    assert len(variants) == 10
    for i, name in enumerate(SENSOR_NAMES):
        assert np.any(clean[i] != noisy[i])
        np.testing.assert_array_equal(variants["무교란"][i], clean[i])
        np.testing.assert_array_equal(variants[ALL_NOISE][i], noisy[i])
        for j in range(4):
            np.testing.assert_array_equal(variants[name + "만"][j], (noisy if i == j else clean)[j])
            np.testing.assert_array_equal(variants["전체 중 " + name + " 제외"][j], (clean if i == j else noisy)[j])


def test_independent_confidence_penalties_and_validity():
    # Same flat stance, one wheel displaced, one leg moving, both, and invalid.
    q = np.tile(Q, (5, 1))
    q[[1, 3], 2] += 0.6
    q[4, 0] = np.nan
    qd = np.zeros_like(q)
    qd[[2, 3], 3] = 9.0
    g = np.tile([0, 0, -1.0], (5, 1))
    result = estimate_plane(q, g, gyro_b=np.zeros_like(g), qd=qd)
    geometric = estimate_plane(q, g)
    np.testing.assert_allclose(result.normal_b, geometric.normal_b, equal_nan=True)
    expected = np.clip((result.spread_m - 0.04) / 0.08, 0, 1) / (1 + (result.residual_m / 0.01) ** 2)
    expected /= 1 + (result.normal_speed_std_mps / 0.15) ** 2
    np.testing.assert_array_equal(result.confidence, np.where(result.valid, expected, 0))
    masks = confidence_masks(result, 0.7)
    assert masks["기존"].tolist() == [True, False, False, False, False]
    assert masks["잔차 제외"].tolist() == [True, True, False, False, False]
    np.testing.assert_array_equal(masks["속도 제외"], geometric.valid & (geometric.confidence >= 0.7))
    assert masks["속도 제외"].tolist() == [True, False, True, False, False]
    assert masks["둘 다 제외"].tolist() == [True, True, True, True, False]
    assert all(not x[-1] for x in confidence_masks(result, 0).values())


def test_diagnose_matches_standard_evaluation(tmp_path):
    case, trace = write_fixture(tmp_path)
    gates, samples, breakdown = diagnose(tmp_path, 1, 0.7)
    assert len(gates) == 10
    for label, noise in (("무교란", 0), (ALL_NOISE, 1)):
        original = next(score_case(case, trace, Q, 0.02, noise, 0.7))
        gate = gates[label]["기존"]
        assert gate.total == original["count"] and gate.trusted == original["trusted"]
        assert gate.delays == ([] if original["delay"] is None else [original["delay"]])
        np.testing.assert_array_equal(samples[label][0][0], original["normal"])
        np.testing.assert_array_equal(samples[label][0][1], original["slope"])
    assert breakdown[("up15", "전체 고정")][1] == gates[ALL_NOISE]["기존"].trusted
    assert gates["관절속도만"]["기존"].trusted < 30
    assert gates["관절속도만"]["속도 제외"].trusted == 30
    assert gates["중력 방향만"]["기존"].trusted == 30
    assert np.mean(samples["중력 방향만"][0][1]) > 0.5


def test_confirmation_boundaries_and_quality_denominators():
    stats = GateStats()
    ok = np.ones(6, bool)
    for _ in range(2):
        stats.add(ok, np.zeros(6), ok, 0.02)
    assert stats.confirmation == "0/2"
    stats.add(ok, np.array([np.nan, 0, 4, 3, 0, 2]), ~ok, 0.02)
    assert stats.unsupported == 6 and stats.inaccurate == 1 and stats.scored == 17
    assert stats.trusted == stats.total == 18
    stats.add(np.ones(10, bool), np.zeros(10), np.ones(10, bool), 0.02)
    assert stats.confirmation == "1/4" and stats.delays == [0.2]


def test_diagnostic_cli_separates_candidates_and_honors_options(tmp_path, capsys):
    for name in ("holding_baseline", "holding_obs"):
        write_fixture(tmp_path / name)
    main([str(tmp_path), "--diagnose"])
    report = capsys.readouterr().out
    assert "교란 배율은 1" in report and report.count("## holding_") == 2
    assert report.count("| 무교란 | 100.00 | 0.000 / 0.000 | 0.000 | 100.00 | — / 100.00 | 1/1 | 0.200 |") == 2
    assert "관절속도만" in report and "전체 중 자이로 제외" in report
    assert "잔차 제외" in report and "속도 제외" in report
    out = tmp_path / "diagnostic.md"
    argv = [str(tmp_path), "--diagnose", "--sensor-noise", "0.5", "--threshold", "0.62", "--output", str(out)]
    main(argv)
    assert "교란 배율은 0.5" in out.read_text() and "0.62 이상" in out.read_text()
    with pytest.raises(FileExistsError):
        main(argv)


def test_diagnostic_phase_rates_use_disjoint_hold_samples(tmp_path):
    _, t = write_fixture(tmp_path)
    t["mode"][:10] = 1
    t["diagnostic_full_holding"][:20] = False
    t["diagnostic_joint_velocity"][:15, 0] = 9.0
    np.savez(tmp_path / "batch_000/trace.npz", **{k: v[:, None] for k, v in t.items()})
    gates, _, breakdown = diagnose(tmp_path, 0, 0.7)
    base = gates[ALL_NOISE]["기존"]
    assert base.hold_counts == {"바퀴 고정": (5, 10), "전체 고정": (10, 10)}
    assert base.trusted == 15
    assert breakdown[("up15", "감속")].tolist() == [10, 0, 0, 10, 10]
    assert breakdown[("up15", "바퀴 고정")].tolist() == [10, 5, 5, 10, 10]
    assert breakdown[("up15", "전체 고정")].tolist() == [10, 10, 10, 10, 10]
