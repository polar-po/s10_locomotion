"""Exercise the shell wrapper with a fake uv, without importing any simulator code."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
DEFAULT = "results/v27_torque_abd_20261228_161236_40619"
COMPARE = ["-m", "s10_locomotion.torque_comparison"]


@pytest.fixture
def wrapper(tmp_path):
    script = Path("scripts/trace_walk_gains.sh")
    (tmp_path / "scripts").mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / script, tmp_path / script)
    uv = tmp_path / "uv"
    uv.write_text(
        """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

assert sys.argv[1:4] == ["run", "--locked", "python"] and "PYTHONPATH" not in os.environ
args = sys.argv[4:]
with Path("calls").open("a") as out:
    print(json.dumps(args), file=out)
if "--condition" in args:
    label = args[args.index("--condition") + 1]
    print(label, file=sys.stderr)
    if "--plan" not in args:
        Path(args[args.index("--output") + 1]).mkdir()
else:
    label = "check" if "--check-gains-baseline" in args else "compare"
if os.environ.get("FAIL_CALL") == label:
    sys.exit(23)
"""
    )
    uv.chmod(0o755)
    checkpoint = tmp_path / "model with spaces.pt"
    checkpoint.touch()
    for baseline in (DEFAULT, "custom baseline"):
        path = tmp_path / baseline / "A"
        path.mkdir(parents=True)
        (path / "summary.json").write_text(
            json.dumps(dict(checkpoint=str(checkpoint), seed=17, policy_steps=739, max_events=32))
        )

    def run(*args, fail="", status=0):
        env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", PYTHONPATH="excluded", FAIL_CALL=fail)
        result = subprocess.run(["bash", script, *args], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert result.returncode == status, result.stderr
        return [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]

    return run


def test_plan_checks_defaults_without_output(wrapper, tmp_path):
    check, kd, kp = wrapper("--plan")
    assert check == [*COMPARE, DEFAULT, "--check-gains-baseline"]
    for args, name in ((kd, "KD"), (kp, "KP")):
        assert args[:4] == ["-u", "scripts/trace_walk_torque.py", "--condition", name]
        assert "--plan" in args and "--output" not in args
    assert list((tmp_path / "results").iterdir()) == [tmp_path / DEFAULT]


def test_trace_uses_baseline_and_compares_in_order(wrapper, tmp_path):
    root = "new results/run"
    check, kd, kp, compare = wrapper("--baseline", "custom baseline", "--output", root)
    assert check == [*COMPARE, "custom baseline", "--check-gains-baseline"]
    for args, name in ((kd, "KD"), (kp, "KP")):
        assert args[:4] == ["-u", "scripts/trace_walk_torque.py", "--condition", name]
        options = dict(zip(args[4::2], args[5::2], strict=True))
        assert options == {
            "--viz": "none",
            "--checkpoint": str(tmp_path / "model with spaces.pt"),
            "--steps": "739",
            "--max-events": "32",
            "--seed": "17",
            "--output": f"{root}/{name}",
        }
        assert (tmp_path / root / f"{name}.log").read_text().strip() == name
    assert compare == [*COMPARE, root, "--baseline", "custom baseline"]


@pytest.mark.parametrize(("label", "count"), [("check", 1), ("KD", 2), ("KP", 3)])
def test_failure_stops_before_next_condition_or_report(wrapper, tmp_path, label, count):
    calls = wrapper(fail=label, status=23)
    assert len(calls) == count
    assert len(list((tmp_path / "results").glob("v27_torque_gains_*"))) == int(label != "check")


def test_existing_directory_is_protected(wrapper, tmp_path):
    (tmp_path / "KD.log").write_text("keep")
    assert len(wrapper("--output", ".", status=1)) == 1
    assert (tmp_path / "KD.log").read_text() == "keep"
