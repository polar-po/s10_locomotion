"""V28 Walk compatibility checks using only configuration, CPU tensors and dry-run plans."""

import json
from types import SimpleNamespace

import pytest
import test_stage1_v26 as v26
import torch

from s10_locomotion import stop_recovery_evaluation as evaluation
from s10_locomotion.baseline_runner import control_contract, validate_contract
from s10_locomotion.playback import SensorControlKeyboardCommand, configure_keyboard, validate_checkpoint_revision
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.sensor_measurements import sample_snapshot
from s10_locomotion.sensor_metrics import SensorMetricsLogger
from s10_locomotion.sensor_symmetry import SensorReflection
from s10_locomotion.stop_recovery_cases import make_cases
from s10_locomotion.stop_recovery_trials import motor_draws
from s10_locomotion.wheel_control import EntryWindow

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage1V28-Walk"


def test_keyboard_playback_and_checkpoint_guard(monkeypatch):
    cfg, _ = evaluation.prepare(SimpleNamespace(task=TASK, checkpoint=None))
    saved = control_contract(cfg)
    assert saved["revision"] == 28 and saved["fixed_leg_kd"] == 1.5
    infos = {"s10_control_contract": saved}
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {"infos": infos})
    assert validate_checkpoint_revision("metadata-only", cfg) is infos
    configure_compact_terrain(cfg)
    configure_keyboard(cfg)
    validate_contract(cfg, saved)
    assert cfg.commands.base_velocity.class_type is SensorControlKeyboardCommand
    assert cfg.terminations.time_out is None and cfg.curriculum.terrain_levels is None
    terrain = cfg.scene.terrain.terrain_generator
    assert (terrain.size, terrain.num_rows, terrain.num_cols) == ((4.0, 4.0), 5, 5)
    assert set(terrain.sub_terrains) == {"flat", "low_rough", "waves", "slope", "slope_inv"}
    for key in ("fixed_leg_kd", "revision"):
        infos["s10_control_contract"] = {**saved, key: 1.25 if key == "fixed_leg_kd" else 27}
        with pytest.raises(ValueError, match="contract differs"):
            validate_checkpoint_revision("metadata-only", cfg)


def test_walk_history_and_capture_diagnostics(monkeypatch):
    from isaaclab_tasks.utils import resolve_task_config

    from s10_locomotion.training import v19_training_args

    def config(kind):
        assert kind == "Walk"
        args = tuple(v19_training_args(["--task", TASK])[2:])
        return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=args)

    monkeypatch.setattr(v26, "config", config)
    env, term, *_ = v26.fixture(monkeypatch)
    mirror = SensorReflection(env.cfg, "cpu")
    history = torch.arange(5 * 68, dtype=torch.float32).view(1, -1)
    torch.testing.assert_close(mirror.policy(mirror.policy(history)), history)
    assert mirror.frame_sign[-4:].tolist() == [-1, -1, 1, 1]
    assert mirror.frame[59] == 59
    assert isinstance(term.controller, EntryWindow)
    term.controller.state.fill_(term.controller.DECELERATION)
    term.controller.good_ticks.fill_(2)
    snap = sample_snapshot(term)
    assert snap["entry_progress"].eq(2 / term.controller.count).all()
    assert torch.equal(snap["full_yaw_ok"], term.full_hold.yaw_ok)
    assert SensorMetricsLogger(None, term.diagnostics).detail_period == 25


def test_walk_shape_plan_and_holding_guards(capsys):
    args = ["--plan", "--task", TASK, "--terrains", "flat", "--profiles", "lateral_left", "full_push_yaw_strong"]
    evaluation.main(
        [
            *args,
            "--repeats",
            "1",
            "--command-shape",
            "step",
            "accel_ramp",
            "--holding-trial",
            "baseline",
            "obs",
            "--leg-domain",
            "varied",
            "--compact",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["total_cases"] == 8 and plan["control_contract"]["fixed_leg_kd"] == 1.5
    assert all(c["conditions"].startswith("V28 ") and "fixed leg Kd 1.5" in c["conditions"] for c in plan["candidates"])
    for flags in (["--v26-trial", "kd125"], ["--leg-kd", "1.25"], ["--leg-controller", "nominal_pd"]):
        with pytest.raises(SystemExit):
            evaluation.main([*args, *flags])


@pytest.mark.parametrize("domain", ["nominal", "delay", "gains", "varied"])
def test_matched_draws_preserve_other_parameters(domain):
    cfg, _ = evaluation.prepare(SimpleNamespace(task=TASK, checkpoint=None))
    cases = make_cases(["flat"], ["change_restart"], 2, 42)
    motor = cfg.scene.robot.actuators["joint"]
    original = motor_draws(cases, motor, domain, motor.damping)
    fixed = motor_draws(cases, motor, domain, motor.damping, fixed_kd=cfg.fixed_leg_kd)
    assert fixed == [dict(row, kd=[1.5] * 12) for row in original]
    assert (fixed != original) == (domain in ("gains", "varied"))
