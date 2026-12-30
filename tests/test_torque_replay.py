"""CPU-only S10 torque checks with synthetic traces and the local robot model."""

import numpy as np
import pytest

from s10_locomotion import torque_replay as tr

pytestmark = pytest.mark.unit


def wave():
    n = tr.STEPS + 1
    ones = np.ones((n, 12))
    w = {
        "leg_q": ones * 0,
        "leg_target": ones * 0,
        "leg_qd": ones * 0,
        "kp": ones * 0,
        "kd": ones * 1.5,
        "bias": ones * 0,
        "strength": ones,
        "t_n_vel": np.full((n, 1), 0.2),
        "leg_torque_applied": ones * 0,
        "force_w": ones * 0,
        "force_valid": np.ones(n),
        "valid": np.ones(n),
        "episode": np.zeros((n, 1)),
        "wheel_q": np.zeros((n, 4)),
        "wheel_qd": np.zeros((n, 4)),
        "wheel_torque_applied": np.zeros((n, 4)),
        "root_quat_w": np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)),
        "root_lin_vel_b": np.zeros((n, 3)),
        "root_ang_vel_b": np.zeros((n, 3)),
    }
    w["leg_qd"][:, 8] = 15 * (-1.0) ** np.arange(n)
    w["leg_q"][:, 8] = np.arange(n) * 0.01
    w["leg_torque_applied"] = -1.5 * w["leg_qd"]
    return w


def test_threshold_and_work_use_correct_interval():
    assert tr.flips(np.array([-25.0, 20.0, -21.0, 21.0, 22.0]), 20).tolist() == [False, False, True, False]
    w = wave()
    out = tr.observed(w, 8, 3, 20.0)
    assert out["fixed_target"] == out["velocity_crossed"] == out["opposes_initial_velocity"] == 3
    assert out["positive_interval_work"] == 2
    w["leg_torque_applied"][0, 8] -= 2
    with pytest.raises(ValueError, match="reconstructed PD"):
        tr.observed(w, 8, 3, 20.0)


def test_motor_clips_before_strength_and_accounts_for_current_velocity():
    speed = np.array([25.76, -25.76])
    assert np.allclose(tr.motor(0, speed, np.array([1, -1]), 100, 0, 0, 1.1, 0.1), 0)
    assert np.allclose(tr.motor(0, speed, np.array([-1, 1]), 100, 0, 0, 1.1, 0.1), [-55, 55])


def test_force_applies_to_previous_interval():
    w = wave()
    w["force_w"][0, 6] = 10
    assert tr.unloaded(w, 2)
    w["force_w"][-1, 6] = 3
    assert not tr.unloaded(w, 2)
    assert tr.unloaded(w, 3)
    w["force_valid"][-1] = False
    assert not tr.unloaded(w, 3)


def test_window_rejects_boundary(tmp_path):
    folder = tmp_path / "bursts"
    folder.mkdir()
    w = wave()
    w["episode"][-1] = 1
    np.savez(
        folder / "sample.npz",
        axis=8,
        env_id=[0],
        offset_ms=(np.arange(tr.STEPS + 1) - 1) * 5,
        **{k: v[:, None] for k, v in w.items()},
    )
    with pytest.raises(ValueError, match="episode boundary"):
        tr.read_window(tmp_path, dict(file="sample.npz", env=0, run_ticks=3, episode=0), 8)


def test_replay_holds_torque_across_substeps_and_resets_each_arm():
    pin = pytest.importorskip("pinocchio")
    model = pin.buildModelFromUrdf(str(tr.URDF_PATH), pin.JointModelFreeFlyer())
    w = wave()
    w["kp"][:] = 80
    w["leg_target"][1:, 8] = -0.10
    baseline = tr.simulate(pin, model, w, 8, "pd200_physics400", 20)
    held = tr.simulate(pin, model, w, 8, "hold_target", 20)
    assert held["torque_nm"][:2] == baseline["torque_nm"][:2] == [-22.5] * 2
    assert held["torque_nm"][2] != baseline["torque_nm"][2]
    for arm in tr.ARMS:
        result = tr.simulate(pin, model, w, 8, arm, 20)
        assert result["torque_nm"][0] == -22.5
        assert len(result["torque_nm"]) == tr.STEPS * tr.ARMS[arm][0]
        assert np.isfinite(result["velocity_rmse_rad_s"])
    assert baseline == tr.simulate(pin, model, w, 8, "pd200_physics400", 20)


def test_knee_sweep_changes_coupling_not_locked_inertia():
    pin = pytest.importorskip("pinocchio")
    model = pin.buildModelFromUrdf(str(tr.URDF_PATH), pin.JointModelFreeFlyer())
    sweep = tr.mirrored_sweep(pin, model, 2, np.zeros(4))
    for side in ("hl", "hr"):
        free, locked = (np.array([r[side][key] for r in sweep]) for key in ("free_kg_m2", "locked_kg_m2"))
        assert np.all((free > 0) & (free <= locked))
        assert np.allclose(locked, locked[0])
        assert not np.allclose(free, free[0])


def test_reference_uses_full_population_and_preserves_nominal():
    pin = pytest.importorskip("pinocchio")
    model = pin.buildModelFromUrdf(str(tr.URDF_PATH), pin.JointModelFreeFlyer())
    bodies = list(model.inertias)[1:]
    names = list(model.names)[2:]
    dyn = {
        "body_names": ["base_link", *(n.removesuffix("_joint") for n in names)],
        "joint_names": names,
        "body_mass": np.asarray([[body.mass for body in bodies]]) * np.array([[1.0], [2.0]]),
        "body_inertia_raw": np.asarray([[body.inertia for body in bodies]]) * np.array([1.0, 2.0])[:, None, None, None],
        "body_com_pos_b": np.asarray([[body.lever for body in bodies]] * 2),
        "joint_armature": np.zeros((2, 16)),
    }
    tr.load_model(pin, dyn, 0)
    ref = tr.inertia_reference(pin, dyn, 2)
    for side in ("hl", "hr"):
        assert ref["median"][side] == pytest.approx(1.5 * ref["nominal"][side])
    dyn["joint_names"] = names[::-1]
    with pytest.raises(ValueError, match="layout"):
        tr.load_model(pin, dyn, 0)


def test_feedback_and_torque_envelope_have_independent_speed_samples(monkeypatch):
    pin = pytest.importorskip("pinocchio")
    model = pin.buildModelFromUrdf(str(tr.URDF_PATH), pin.JointModelFreeFlyer())
    inputs = []
    original = tr.motor

    def log(q, v, *args, damping_velocity):
        inputs.append((q.copy(), v.copy(), damping_velocity.copy()))
        return original(q, v, *args, damping_velocity=damping_velocity)

    monkeypatch.setattr(tr, "motor", log)
    for arm, changed in (("p400_only", 0), ("sat400_only", 1), ("d400_only", 2)):
        inputs.clear()
        tr.simulate(pin, model, wave(), 8, arm, 20)
        for i in range(3):
            assert np.array_equal(inputs[0][i], inputs[1][i]) == (i != changed)
