"""새 점검 도구의 기록 판정만 검사합니다. 액추에이터·CUDA·시뮬레이터는 실행하지 않습니다."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

CHECK = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_actuator.py"))


def test_training_blocks_gpu_torque_check(tmp_path, monkeypatch):
    globals_ = CHECK["main"].__globals__
    monkeypatch.setitem(globals_, "active_training", lambda: [{"pid": 100, "entrypoint": "scripts/train.py"}])

    def forbidden(*args, **kwargs):
        pytest.fail("학습 중에는 액추에이터 모델을 만들면 안 됩니다.")

    monkeypatch.setitem(globals_, "load_implementation", forbidden)
    output = tmp_path / "blocked"
    monkeypatch.setattr(sys, "argv", ["check_actuator.py", "--output", str(output)])
    with pytest.raises(SystemExit) as result:
        CHECK["main"]()
    assert result.value.code == 2
    assert json.loads((output / "report.json").read_text())["status"] == "blocked_training_active"
    assert not (output / "traces.npz").exists()


def test_comparison_rejects_torque_error_and_nonfinite_values():
    compare = CHECK["compare_arrays"]
    assert compare(np.zeros(2), np.zeros(2), 2e-5, 1e-5)["passed"]
    assert not compare(np.ones(2), np.zeros(2), 2e-5, 1e-5)["passed"]
    for value in (np.nan, np.inf):
        result = compare(np.array([value]), np.array([value]), 2e-5, 1e-5)
        assert not result["passed"]
        assert result["max_abs_error_nm"] is None
    with pytest.raises(ValueError, match="shape"):
        compare(np.zeros((2, 1)), np.zeros(2), 2e-5, 1e-5)


def test_formula_delays_commands_but_partial_reset_clears_only_selected_histories():
    inputs = {
        key: np.zeros((CHECK["STEPS"], 4, 1), dtype=np.float32)
        for key in ("q", "qd", "target_q", "target_qd", "effort")
    }
    inputs["target_qd"][:] = np.arange(CHECK["STEPS"])[:, None, None] / 4
    inputs["effort"][:] = 123
    torque = CHECK["formula_torque"](inputs, CHECK["GROUPS"]["wheels"], CHECK["PROFILES"]["nominal"], 2)
    np.testing.assert_allclose(torque[0], 0)
    np.testing.assert_allclose(torque[3], 0.2)
    np.testing.assert_allclose(torque[18, [0, 2]], 3.2)
    np.testing.assert_allclose(torque[18, [1, 3]], 3.6)


@pytest.mark.parametrize("change", [None, "implementation", "source", "protocol", "input", "torque"])
def test_reference_checks_provenance_inputs_and_torque(tmp_path, change):
    arrays = {"legs/nominal/q": np.zeros((2, 4, 12)), "legs/nominal/torque": np.ones((2, 4, 12))}
    contract = {"protocol": CHECK["PROTOCOL"]}
    metadata = {"implementation": "deep-original", "source_sha256": CHECK["UPSTREAM_SHA256"], "contract": contract}
    stored = {key: value.copy() for key, value in arrays.items()}
    if change == "implementation":
        metadata["implementation"] = "project-current"
    elif change == "source":
        metadata["source_sha256"] = "wrong"
    elif change == "protocol":
        metadata["contract"] = {"protocol": "other"}
    elif change == "input":
        stored["legs/nominal/q"][0, 0, 0] = 1
    elif change == "torque":
        stored["legs/nominal/torque"][0, 0, 0] += 1
    path = tmp_path / "reference.npz"
    np.savez(path, **stored, metadata=np.array(json.dumps(metadata)))
    if change in ("implementation", "source", "protocol", "input"):
        with pytest.raises(ValueError):
            CHECK["compare_reference"](arrays, path, contract, 2e-5, 1e-5)
    else:
        result, _ = CHECK["compare_reference"](arrays, path, contract, 2e-5, 1e-5)
        assert result["legs/nominal"]["passed"] == (change is None)
