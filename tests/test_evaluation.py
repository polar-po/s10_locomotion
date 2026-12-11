"""평가 집계와 조건 일치를 물리 환경 없이 검사합니다."""

import json

import numpy as np
import pytest

from s10_locomotion.evaluation import cases_for, configure_evaluation, summarize
from s10_locomotion.evaluation_compare import load_pair
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v6 import S10Stage1DriveV6EnvCfg


def test_failed_trial_cannot_gain_success_from_autoreset_or_shorter_denominator():
    shape = (8, 2)
    a = {
        "time": np.array([4, 6, 8, 10, 12, 13, 14, 16]),
        "done": np.zeros(shape, bool),
        "velocity": np.zeros((*shape, 3)),
        "command": np.zeros((*shape, 3)),
        "wheel_speed": np.zeros((*shape, 4)),
        "contact": np.ones((*shape, 4), bool),
        "expected_contact": np.ones((*shape, 4), bool),
        "width": np.full((*shape, 2), 0.36),
        "q": np.zeros((*shape, 16)),
        "torque": np.zeros((*shape, 16)),
        "contact_slip": np.zeros((*shape, 4)),
    }
    a["done"][2, 0] = True
    cases = [dict(angle=0, name="stop", repeat=r, command=(0, 0, 0)) for r in range(2)]
    rows = summarize(cases, a)
    assert rows[0]["first_reset_s"] == 8
    assert rows[0]["motion"]["tracking_fraction"] == 0.5
    assert rows[0]["braking"]["quiet_fraction"] == 0
    assert rows[1]["motion"]["tracking_fraction"] == 1


def test_adaptive_support_evaluation_uses_the_recorded_shared_criteria():
    shape = (6, 1)
    arrays = {
        "time": np.array([4, 6, 10, 13, 14, 16]),
        "done": np.zeros(shape, bool),
        "velocity": np.zeros((*shape, 3)),
        "command": np.zeros((*shape, 3)),
        "wheel_speed": np.zeros((*shape, 4)),
        "contact": np.ones((*shape, 4), bool),
        "expected_contact": np.ones((*shape, 4), bool),
        "width": np.full((*shape, 2), 0.36),
        "q": np.zeros((*shape, 16)),
        "qd": np.zeros((*shape, 16)),
        "angles": np.zeros((*shape, 2)),
        "torque": np.zeros((*shape, 16)),
        "contact_slip": np.zeros((*shape, 4)),
        "adaptive_support": np.zeros(shape, bool),
        "support_quality": np.full(shape, 0.8),
        "support_ratios": np.full((*shape, 7), 2.0),
    }
    cases = [dict(angle=0, name="stop", repeat=0, command=(0, 0, 0))]
    row = summarize(cases, arrays, support_metrics=True)[0]
    for phase in ("motion", "braking"):
        assert row[phase]["quiet_fraction"] == 1
        assert row[phase]["support_fraction"] == 0
        assert row[phase]["support_quality_mean"] == pytest.approx(0.8)
        assert row[phase]["support_ratio_p95"] == [2.0] * 7


def test_fixed_evaluation_preserves_residual_action_and_freezes_noise_and_curriculum():
    cfg = S10Stage1DriveV6EnvCfg()
    original_action = cfg.actions.to_dict()
    cases = cases_for(False)
    configure_evaluation(cfg, cases)
    assert len(cases) == 64 and cfg.scene.num_envs == 64
    assert cfg.actions.to_dict() == original_action
    assert not cfg.commands.base_velocity.curriculum_enabled
    assert not cfg.observations.policy.enable_corruption
    assert cfg.commands.base_velocity.evaluation_targets[8] == (0, 0, 0.4)
    assert cfg.scene.terrain.terrain_generator.sub_terrains["slope_5"].angle_degrees == 5


def test_comparison_refuses_different_commands_or_randomization(tmp_path):
    cases = cases_for(False)
    metadata = dict(
        status="completed",
        cases=cases,
        seed=42,
        randomized=False,
        dt=0.02,
        conditions="fixed",
        task="Research-S10-Stage1-Drive",
    )
    for name in ("a", "b"):
        p = tmp_path / name
        p.mkdir()
        (p / "metadata.json").write_text(json.dumps(metadata))
        (p / "summary.json").write_text("[]")
    load_pair(tmp_path / "a", tmp_path / "b")
    metadata["randomized"] = True
    (tmp_path / "b/metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="randomized"):
        load_pair(tmp_path / "a", tmp_path / "b")


def test_oracle_comparison_checks_locomotion_mode_and_estimation_is_time_aligned(tmp_path):
    metadata = dict(status="completed", cases=[], seed=42, randomized=False, dt=0.02, conditions="fixed")
    for name, task in (("a", "Research-S10-Stage1V6-Drive"), ("b", "Research-S10-Stage1V7-Drive-Oracle")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "metadata.json").write_text(json.dumps(metadata | {"task": task}))
        (folder / "summary.json").write_text("[]")
    load_pair(tmp_path / "a", tmp_path / "b")
    (tmp_path / "b/metadata.json").write_text(json.dumps(metadata | {"task": "Research-S10-Stage1V7-Walk-Oracle"}))
    with pytest.raises(ValueError, match="주행과 보행"):
        load_pair(tmp_path / "a", tmp_path / "b")


def test_velocity_estimation_summary_uses_recorded_same_time_body_velocity():
    shape = (2, 1)
    arrays = {
        "time": np.array([4, 5]),
        "done": np.zeros(shape, bool),
        "velocity": np.full((*shape, 3), 100.0),  # step 이후 주행 속도로 정답을 대체하면 안 됩니다.
        "command": np.zeros((*shape, 3)),
        "wheel_speed": np.zeros((*shape, 4)),
        "contact": np.ones((*shape, 4), bool),
        "expected_contact": np.ones((*shape, 4), bool),
        "width": np.zeros((*shape, 2)),
        "q": np.zeros((*shape, 16)),
        "torque": np.zeros((*shape, 16)),
        "contact_slip": np.zeros((*shape, 4)),
        "velocity_estimate_b": np.array([[[2.0, -1, 0]], [[0.0, 1, 0]]]),
        "velocity_true_b_before_action": np.zeros((*shape, 3)),
    }
    result = summarize([dict(angle=0, name="forward", command=(0.3, 0, 0), repeat=0)], arrays)
    estimate = result[0]["motion"]["velocity_estimator"]
    np.testing.assert_allclose(estimate["rmse_xyz"], [2**0.5, 1, 0])
    np.testing.assert_allclose(estimate["bias_xyz"], [1, 0, 0])
