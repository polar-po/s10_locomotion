"""V28 metadata, checkpoint guards and mock launcher. No policy or simulator execution."""

import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest

from isaaclab_tasks.utils import resolve_task_config

import s10_locomotion.tasks  # noqa: F401
from s10_locomotion import baseline_runner as runner
from s10_locomotion import experiment_reports
from s10_locomotion.experiment_reports import _v19_progress
from s10_locomotion.training import v19_training_args

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage1V28-Walk"


def config(task=TASK, play=False):
    overrides = () if play else tuple(v19_training_args(["--task", task])[2:])
    return resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=overrides, play_mode=play)


def test_v28_walk_registration_and_contract(monkeypatch):
    assert "Research-S10-Stage1V28-Drive" not in gym.registry
    cfg, agent = config()
    cfg.validate()
    assert cfg.stage1_revision == 28 and cfg.commands.base_velocity.walking
    assert cfg.balanced_training and cfg.deceleration_noise_scale == 0.05
    assert agent.experiment_name == "s10_stage1_walk_v28" and agent.max_iterations == 5000
    old, _ = config("Research-S10-Stage1V27-Walk")
    previous = runner.control_contract(old)
    current = runner.control_contract(cfg)
    assert current["fixed_leg_kd"] == cfg.fixed_leg_kd == 1.5 and "fixed_leg_kd" not in previous
    assert current["wheel_first_entry"] == previous["wheel_first_entry"]
    assert current["full_hold"] == previous["full_hold"]
    assert runner.training_profile(cfg) == runner.training_profile(old)
    play, _ = config(play=True)
    runner.prepare_playback_contract(play, current)
    with pytest.raises(ValueError, match="contract differs"):
        runner.prepare_playback_contract(old, current)

    # Only the metadata checks should run, before the runner ever touches policy weights.
    resume = object.__new__(runner.SensorHistoryRunner)
    resume.env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg))
    for invalid in (
        previous,
        dict(current, fixed_leg_kd=1.6),
        {k: v for k, v in current.items() if k != "fixed_leg_kd"},
    ):
        with pytest.raises(ValueError, match="contract differs"):
            runner.prepare_playback_contract(play, invalid)
        monkeypatch.setattr(
            runner.torch, "load", lambda *a, data=invalid, **kw: {"infos": {"s10_control_contract": data}}
        )
        with pytest.raises(ValueError, match="contract differs"):
            resume.load("synthetic.pt")
    old.stage1_revision = 28
    with pytest.raises(ValueError, match="env.stage1_revision"):
        runner.control_contract(old)


def test_v28_training_guards_and_progress():
    for override in ("env.balanced_training=false", "agent.initial_v19_checkpoint=old.pt"):
        with pytest.raises(ValueError, match="V28"):
            v19_training_args(["--task", TASK, override])
    for task, override in ((TASK, "env.stage1_revision=27"), ("Research-S10-Stage1V27-Walk", "env.stage1_revision=28")):
        with pytest.raises(ValueError, match="env.stage1_revision"):
            v19_training_args(["--task", task, override])
    for revision in (27, 28):
        counters = {"recovery": 1, "gait_leg_forward_fl_frames": 10, "knee_bin_hl_high_open_ticks": 0}
        report = "\n".join(_v19_progress({f"V{revision}/Events/{k}": [(0, v, 0)] for k, v in counters.items()}))
        assert f"V{revision} 직선 보행 다리별 비교" in report
        assert f"V{revision} 이동 중 비접촉 스윙의 뒷무릎 반전" in report


def test_summary_records_leg_gain(tmp_path, monkeypatch):
    run = tmp_path / "logs/s10_stage1_walk_v28/example"
    params = run / "params"
    params.mkdir(parents=True)
    (params / "env.yaml").write_text(
        "stage1_revision: 28\nfixed_leg_kd: 1.5\n"
        "rewards:\n  posture:\n    params:\n      knee_onset_rad: 0.4363323129985824\n"
    )
    (params / "agent.yaml").write_text("max_iterations: 5000\n")
    monkeypatch.setattr(experiment_reports, "source_provenance", lambda root: {})
    monkeypatch.setattr(experiment_reports, "_load_scalars", lambda path: {"Train/mean_reward": [(0, 1, 1)]})
    output = experiment_reports.export_training_report(run, root=tmp_path, coverage=[])
    report = (output / "summary.md").read_text()
    assert "고정 Kd는 1.5" in report and "무릎 굽힘이 25°" in report


def test_knee_table_uses_sample_counts_in_500_iteration_windows():
    counters = {
        "recovery": (0, 0, 0),
        "knee_move_frames": (20, 80, 0),
        "knee_below_fl": (10, 0, 0),
        "knee_below_fr": (0, 20, 0),
        "knee_below_hl": (5, 25, 0),
        "knee_below_hr": (0, 0, 0),
        "knee_extra_sum": (2.0, 3.0, 0.0),
    }
    events = {f"V28/Events/{key}": [(0, a, 0), (499, b, 0), (500, c, 0)] for key, (a, b, c) in counters.items()}
    report = "\n".join(_v19_progress(events))
    assert "| 0–499 | 100 | 10 | 20 | 30 | 0 | 0.05 |" in report
    assert "| 500–500 | 0 | — | — | — | — | — |" in report
    previous = {tag.replace("V28", "V27"): rows for tag, rows in events.items()}
    assert "표본당 추가 자세 비용" not in "\n".join(_v19_progress(previous))


def test_walk_launcher_with_fake_uv(tmp_path):
    path = tmp_path / "scripts" / "train_stage1_v28.sh"
    path.parent.mkdir()
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / path.name, path)
    stub = tmp_path / "uv"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> jobs\nexit "${MOCK_STATUS:-0}"\n')
    stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", MOCK_STATUS="0")
    subprocess.run(["bash", path], env=env, check=True)
    subprocess.run(["bash", path, "walk", "5000"], env=env, check=True)
    env["MOCK_STATUS"] = "8"
    assert subprocess.run(["bash", path, "walk", "50"], env=env).returncode == 8
    assert subprocess.run(["bash", path, "drive"], env=env).returncode == 2
    default, explicit, short = (tmp_path / "jobs").read_text().splitlines()
    assert default == explicit and f"--task {TASK}" in default
    assert "--max_iterations 5000" in default and "--num_envs 4096" in default
    assert "--checkpoint" not in default and "--resume" not in default and "--max_iterations 50" in short
