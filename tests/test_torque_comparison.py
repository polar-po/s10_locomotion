"""Synthetic summaries only. No solver, checkpoint or policy required."""

import json

import numpy as np
import pytest

from s10_locomotion.torque_comparison import compare, main

pytestmark = pytest.mark.unit


@pytest.fixture
def runs(tmp_path):
    axes = {
        f"{leg}_{joint}": dict(hits=0, starts=0, longest_run_ticks=0)
        for leg in ("fl", "fr", "hl", "hr")
        for joint in ("hipx", "hipy", "knee")
    }
    axes["hl_knee"].update(hits=10, starts=4, longest_run_ticks=3)
    axes["hr_knee"].update(hits=2, starts=1, longest_run_ticks=2)
    for key in "ABD":
        row = dict(
            task="Research-S10-Stage1V27-Walk",
            condition=key,
            checkpoint="/example",
            iteration=6999,
            leg_order=list(axes),
            seed=42,
            num_envs=4096,
            policy_steps=1200,
            ticks=4800,
            policy_updates=0,
            threshold_nm=20.0,
            physics_dt_s=0.005,
            policy_dt_s=0.02,
            startup_ticks=20,
            skip_nonintegrated_leg_write=True,
            initial={"hits": 3},
            auto={"hits": 4},
            first_target={"initial": dict(mismatch=1, samples=4096), "auto": dict(mismatch=0, samples=0)},
            steady_by_mode={"move": dict(valid_pairs_per_axis=250000, hits=6, by_joint={"hl_knee": 4, "hr_knee": 1})},
            bursts=dict(qualifying=2),
            terrain_sha256="terrain",
            events_sha256="events",
            checkpoint_events_sha256="events",
            by_joint={"hl_knee": {"hits": 99999}},
            steady={"valid_pairs_per_axis": 1_000_000 if key == "A" else 500_000, "by_joint": axes},
            motion={"vx_rmse": 0.15, "yaw_rmse": 0.21, "forward_hl_knee_abs_deg": 42.0},
        )
        (tmp_path / key).mkdir()
        (tmp_path / key / "summary.json").write_text(json.dumps(row))
    return tmp_path


def test_comparison_uses_steady_exposure_per_condition(runs):
    main([str(runs)])
    text = (runs / "comparison.md").read_text()
    assert "(A/report.md) | 1,000,000 | 12 | 1.00 | 10.00 | 2.00 | 4 | 15 |" in text
    assert "(B/report.md) | 500,000 | 12 | 2.00 | 20.00 | 4.00 | 4 | 15 |" in text
    assert "| D | 0.1500 | 0.2100 | 42.0 / — | — / — |" in text
    assert "| A | 250,000 | 6 | 16.00 | 4.00 | 2 |" in text
    assert "| B | 3 | 4 | 1 / 4,096 | — |" in text


@pytest.mark.parametrize("override", [{"seed": 0}, {"startup_ticks": 0}, {"steady": {}}, {"condition": "A"}])
def test_comparison_rejects_incompatible_or_legacy_summaries(runs, override):
    path = runs / "D/summary.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | override))
    with pytest.raises(ValueError):
        compare(runs)


@pytest.fixture
def split(runs):
    root = runs / "new"
    base = json.loads((runs / "A/summary.json").read_text())
    base["first_target"]["initial"]["mismatch"] = 0
    for key, hits in (("A", 12), ("D", 3), ("KD", 6), ("KP", 9)):
        folder = (runs if key in ("A", "D") else root) / key
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "dynamics.npz", body_mass=[0.86, 0.85], body_names=["left", "right"])
        fixed = {"kp": 80 if key in ("KP", "D") else None, "kd": 1.5 if key in ("KD", "D") else None}
        run = dict(base, condition=key, windows=int(key == "D"), max_events=96, native={})
        run["steady"]["hits"] = hits
        run["steady"]["by_joint"]["hl_knee"]["hits"] = hits - 2
        run["steady_by_mode"]["move"]["by_joint"]["hl_knee"] = hits - 2
        run["steady_by_mode"]["move"]["hits"] = hits
        for gain, value in fixed.items():
            low = 100 if value is None else 0
            run["native"][f"exposure_{gain}_low"] = low
            run["native"][f"exposure_{gain}_high"] = run["ticks"] * run["num_envs"] * 12 - low
        if key == "D":
            (folder / "windows").mkdir()
            np.savez(
                folder / "windows/event_0000.npz",
                valid=[[True], [False]],
                kp=[[[80.0]], [[np.nan]]],
                kd=[[[1.5]], [[np.nan]]],
            )
        if key in ("KD", "KP"):
            run.update(fixed_leg_gains=fixed, action_mode="sampled")
            run["leg_gain_ranges"] = {
                name: dict(min=value, max=value, varying_axes=0)
                if value is not None
                else dict(min=0.8, max=1.1, varying_axes=12)
                for name, value in {**fixed, "strength": None}.items()
            }
        (folder / "summary.json").write_text(json.dumps(run))
    return root


def test_gain_comparison_preserves_original_and_compares_both_backgrounds(runs, split):
    old = runs / "comparison.md"
    old.write_text("original")
    main([str(runs), "--check-gains-baseline"])
    main([str(split), "--baseline", str(runs)])
    assert old.read_text() == "original"
    text = (split / "comparison.md").read_text()
    assert "(../A/report.md)" in text and "(../D/report.md)" in text and "(B/report.md)" not in text
    assert "(KD/report.md)" in text and "(KP/report.md)" in text
    assert "| Kd | A → KD | -0.500 | -24.000 |" in text
    assert "| Kd | KP → D | -0.500 | -24.000 |" in text
    assert "| Kp | A → KP | -0.250 | -12.000 |" in text
    assert "| Kp | KD → D | -0.250 | -12.000 |" in text


@pytest.mark.parametrize("failure", ["dynamics", "exploration", "fixed", "random", "strength", "old_d", "reset"])
def test_gain_comparison_rejects_contaminated_runs(runs, split, failure):
    path = split / "KD/summary.json"
    run = json.loads(path.read_text())
    if failure == "dynamics":
        np.savez(split / "KP/dynamics.npz", body_mass=[0.95, 0.85], body_names=["left", "right"])
    elif failure == "exploration":
        run["action_mode"] = "mean"
    elif failure == "fixed":
        run["leg_gain_ranges"]["kd"]["max"] = 1.51
    elif failure == "random":
        run["leg_gain_ranges"]["kp"]["varying_axes"] = 11
    elif failure == "strength":
        run["leg_gain_ranges"]["strength"]["varying_axes"] = 0
    elif failure == "old_d":
        np.savez(runs / "D/windows/event_0000.npz", valid=[[True]], kp=[[[80.0]]], kd=[[[1.41]]])
    else:
        run["first_target"]["auto"]["mismatch"] = 1
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError):
        compare(split, runs)
