"""Only CPU motor fixtures, synthetic checkpoint metadata and reports."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import test_stage1_v26 as v26
import torch
from test_torque_comparison import runs, split  # noqa: F401

from isaaclab.terrains.height_field import HfTerrainBaseCfg

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion import torque_comparison, torque_diagnostic
from s10_locomotion.baseline_runner import control_contract, digest, training_profile
from s10_locomotion.torque_diagnostic import V28_TASK, motor_condition, select_v28_damping
from s10_locomotion.training import v19_training_args

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", ("plan", "both", "abort"))
def test_trace_wrapper_runs_sequentially_with_same_model(tmp_path, mode):
    script = Path("scripts/trace_walk_v28.sh")
    (tmp_path / "scripts").mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / script, tmp_path / script)
    uv = tmp_path / "uv"
    uv.write_text(
        """#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
assert "PYTHONPATH" not in os.environ
with open("calls", "a") as stream:
    print(json.dumps(args), file=stream)
if "A" in args and os.environ["MODE"] == "abort":
    sys.exit(14)
"""
    )
    uv.chmod(0o755)
    checkpoint = tmp_path / "model 4999.pt"
    checkpoint.touch()
    cmd = ["bash", script, "--checkpoint", checkpoint, "--output", "trace results"]
    if mode == "plan":
        cmd.append("--plan")
    env = dict(os.environ, MODE=mode, PATH=f"{tmp_path}:{os.environ['PATH']}", PYTHONPATH="ignore")
    result = subprocess.run(cmd, env=env, cwd=tmp_path, text=True, capture_output=True)
    calls = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
    if mode == "abort":
        assert result.returncode == 14 and len(calls) == 1
        return
    assert result.returncode == 0, result.stderr
    if mode == "both":
        assert calls.pop() == [
            "run",
            "--locked",
            "python",
            "-m",
            "s10_locomotion.torque_comparison",
            "trace results",
            "--v28",
        ]
    else:
        assert not (tmp_path / "trace results").exists()
    for args, condition in zip(calls, ("A", "STRESS"), strict=True):
        assert args[args.index("--condition") + 1] == condition
        assert args[args.index("--task") + 1] == V28_TASK
        assert args[args.index("--checkpoint") + 1] == str(checkpoint)
        assert ("--plan" in args) == (mode == "plan")
        if mode == "both":
            assert args[-2:] == ["--output", f"trace results/{condition}"]


def config(kind="Walk"):
    assert kind == "Walk"
    args = tuple(v19_training_args(["--task", V28_TASK])[2:])
    return resolve_task_config(V28_TASK, "rsl_rl_cfg_entry_point", overrides=args, play_mode=False)


@pytest.mark.parametrize("condition", ("A", "STRESS"))
def test_fixed_damping_or_original_draws_at_all_resets(monkeypatch, condition):
    monkeypatch.setattr(v26, "config", config)
    env, _, leg, _, _ = v26.fixture(monkeypatch)
    motor = leg.motor
    select_v28_damping(leg, condition)
    assert env.cfg.fixed_leg_kd == 1.5
    for ids in (None, torch.tensor([1, 3])):
        motor.reset(ids)
        draw = torch.linspace(1.2, 1.8, 48).reshape(4, 12)
        motor.random_damping[ids] = draw[ids]
        kp, strength = motor.random_stiffness.clone(), motor.motor_strength.clone()
        leg.reset(ids)
        expected = torch.full_like(draw, 1.5) if condition == "A" else draw
        torch.testing.assert_close(motor.random_damping, expected)
        motor.random_damping.copy_(draw)
        motor_condition(env, condition)
        leg.process_actions(torch.zeros_like(draw))
        torch.testing.assert_close(motor.random_damping, expected)
        torch.testing.assert_close(motor.random_stiffness, kp)
        torch.testing.assert_close(motor.motor_strength, strength)


def test_plan_from_metadata_only(tmp_path, capsys):
    cfg, _ = config()
    cfg.validate()
    terrain = cfg.scene.terrain.terrain_generator.copy()
    for sub in terrain.sub_terrains.values():
        sub.size = terrain.size
        if isinstance(sub, HfTerrainBaseCfg):
            sub.horizontal_scale = terrain.horizontal_scale
            sub.vertical_scale = terrain.vertical_scale
            sub.slope_threshold = terrain.slope_threshold
    profile = training_profile(cfg)
    infos = dict(
        s10_control_contract=control_contract(cfg),
        s10_v28_training_mix=digest(profile),
        s10_v28_profile=profile,
        s10_distance_curriculum=dict(
            levels=torch.zeros(terrain.num_cols, dtype=torch.long),
            types=torch.arange(terrain.num_cols),
            generator_sha256=digest(terrain.to_dict()),
            events_sha256=digest(cfg.events.to_dict()),
        ),
    )
    checkpoint = tmp_path / "metadata only.pt"
    torch.save(dict(iter=17, infos=infos), checkpoint)
    cli = ["--checkpoint", str(checkpoint), "--task", V28_TASK, "--plan", "--viz", "none", "--condition"]
    for condition, kd in (("A", 1.5), ("STRESS", None)):
        torque_diagnostic.main([*cli, condition])
        out = capsys.readouterr().out
        metadata = json.loads(out[out.index('{\n  "task"') :])
        assert metadata["fixed_leg_gains"] == {"kp": None, "kd": kd}
        assert metadata["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        assert metadata["revision"] == 28 and metadata["action_mode"] == "sampled"
        assert metadata["policy_updates"] == 0 and metadata["iteration"] == 17
    with pytest.raises(SystemExit):
        torque_diagnostic.main([*cli, "KP"])
    with pytest.raises(SystemExit):
        torque_diagnostic.main(["--checkpoint", str(checkpoint), "--plan", "--condition", "STRESS"])


@pytest.fixture
def traces(split: Path):  # noqa: F811
    root = split / "v28"
    for key, source in (("A", "KD"), ("STRESS", "KP")):
        folder = root / key
        folder.mkdir(parents=True)
        shutil.copy(split / source / "dynamics.npz", folder)
        row = json.loads((split / source / "summary.json").read_text())
        row.update(task=V28_TASK, condition=key, checkpoint_sha256="same")
        row["fixed_leg_gains"]["kp"] = None
        row["leg_gain_ranges"]["kp"] = dict(min=60, max=87, varying_axes=12)
        if key == "STRESS":
            row["leg_gain_ranges"]["kd"] = dict(min=1.2, max=1.8, varying_axes=12)
            row["native"]["exposure_kp_low"] = 100
            row["native"]["exposure_kp_high"] -= 100
        (folder / "summary.json").write_text(json.dumps(row))
    return root


def test_compare_same_policy(traces):
    torque_comparison.main([str(traces), "--v28"])
    report = (traces / "comparison.md").read_text()
    assert "V28 보행" in report and "STRESS/report.md" in report
    assert "1.5000~1.5000 | 0 |" in report and "1.2000~1.8000 | 12 |" in report


@pytest.mark.parametrize("failure", ("task", "checkpoint", "fixed", "random", "missing"))
def test_reject_contaminated_pair(traces, failure):
    path = traces / ("A" if failure == "fixed" else "STRESS") / "summary.json"
    row = json.loads(path.read_text())
    if failure == "task":
        row["task"] = torque_diagnostic.TASK
    elif failure == "checkpoint":
        row["checkpoint_sha256"] = "different"
    elif failure == "fixed":
        row["leg_gain_ranges"]["kd"]["min"] = 1.49
    elif failure == "random":
        row["leg_gain_ranges"]["kd"]["varying_axes"] = 11
    else:
        row["native"]["exposure_kd_low"] -= 1
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        torque_comparison.compare(traces, v28=True)
