"""Isolated synthetic data and model checks. No simulation or saved policy access."""

import json

import numpy as np
import pytest
import torch
from test_ground_online import synthetic

from s10_locomotion.ground_study.features import features
from s10_locomotion.ground_study.learn import EXTENDED_MODELS, model_input, objective, predict
from s10_locomotion.ground_study.online import Learners, final_report, frozen_group
from s10_locomotion.ground_study.online_scene import choose_tiles
from s10_locomotion.ground_study.online_stream import STEPS, Capture, Windows

pytestmark = pytest.mark.unit


def test_world_specific_ema_and_reset():
    rng = np.random.default_rng(74)
    w = Windows(3, 37, expanded=True)
    seq = []
    for start in (0, STEPS):
        d = synthetic(3, start)
        d["sensor"][:, :, 6:18] += rng.normal(size=(STEPS, 3, 12)) * 0.10
        if start:
            d["step"][:, 1] -= STEPS
        seq.append(d["sensor"])
        batch = w.build(d)
    targets = batch["base_b"].reshape(3, -1, 3)[:, -STEPS:].numpy()
    for i in range(3):
        raw = np.concatenate(seq)[:, i]
        if i == 1:
            raw = raw[-STEPS:]
        expected = features(raw, 0, 0)["filtered"][-STEPS:]
        np.testing.assert_allclose(expected, targets[i], atol=1e-6)
    x = torch.randn(3, 20, 65)
    prev = model_input("R", x.flatten(1)).clone()
    x[:, :, 34:] = 1e5
    torch.testing.assert_close(prev, model_input("R", x.flatten(1)))
    assert prev.shape == (3, 680)


def test_extended_masks_reference_and_restore(monkeypatch, tmp_path):
    b = synthetic(64)
    b["tile"][:] = choose_tiles(torch.arange(64), 64, 0).numpy()
    b["load"][:, :, 0] = 0
    b["normal"][:, :, 0] = np.nan
    points = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]])
    b["support_points"] = np.broadcast_to(points, (*b["valid"].shape, 4, 3)).copy()
    b["up_b"] = np.broadcast_to([0.0, 0.0, 1.0], (*b["valid"].shape, 3)).copy()
    c = Capture(64, 17)
    c.add(b, STEPS)
    sets, _ = c.finish()
    data = Windows(64, 4, expanded=True).build(b)
    assert "plane_target" not in data and "support_points" not in data
    ids = data["ids"]
    data["base_b"][ids] = torch.tensor([1.0, 0.0, 0.0])
    models = Learners("cpu", 12, expanded=True)
    for m in EXTENDED_MODELS:
        raw = torch.zeros(len(ids), models.nets[m][-1].out_features, requires_grad=True)
        out = predict(m, raw, data, ids)
        if m in "FGHI":
            torch.testing.assert_close(out["normal"][:, 1], data["base_b"][ids])
        assert ("logit" in out) == (m in "EHI")
        assert ("sigma" in out) == (m in "EGI")
        objective(out, data, ids).backward()
        assert torch.isfinite(raw.grad).all()
        monkeypatch.setattr(models.optim[m], "step", lambda: None)
    models.calibrate([data])
    assert set(models.update(data)) == set(EXTENDED_MODELS)
    data["ok"].zero_()
    assert set(models.update(data)) == set("EHI")
    plan = dict(version=3, task="test", sha256="x", num_envs=64, seed=42, steps=STEPS, history=20)
    plan["models"] = list(EXTENDED_MODELS)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    models.validate(sets["val"], 34, plan, tmp_path)
    saved = Learners("cpu", 6, expanded=True)
    assert saved.restore(tmp_path / "last.pt", plan, tmp_path) == 34
    with pytest.raises(ValueError, match="groups differ"):
        Learners("cpu", 6).restore(tmp_path / "last.pt", plan, tmp_path)
    frozen = frozen_group(tmp_path)
    assert list(frozen) == list(EXTENDED_MODELS)
    report = final_report(sets["test"], frozen, {}, "test")
    assert "3점 공통 지지면 MAE" in report
    (tmp_path / "plan.json").write_text(json.dumps(dict(plan, seed=43)))
    with pytest.raises(ValueError, match="does not belong"):
        frozen_group(tmp_path)
    for m in EXTENDED_MODELS:
        assert f"| 1 | {m} | 전체 |" in report


def test_steps_are_isolated_and_no_wall_normal():
    from types import SimpleNamespace

    from s10_locomotion.ground_study.geometry import SIZE, contact_targets, heights, terrain_mesh
    from s10_locomotion.ground_study.online_scene import TRAIN_TILES, bank

    normal, stairs = bank(13), bank(13, stairs=True)
    assert stairs[: TRAIN_TILES + 18] == normal[: TRAIN_TILES + 18]
    ramps = [x for x in stairs if x["surface"].get("vertical")]
    assert len(ramps) == 2
    for spec in ramps:
        meshes, _ = terrain_mesh(None, SimpleNamespace(size=SIZE, **spec))
        mesh = meshes[0]
        assert mesh.is_watertight and mesh.is_winding_consistent
        surf = spec["surface"]
        grids = heights(surf, spec["sample_seed"])[None]
        h = surf["height"]
        x = np.array([[-0.05, 0.0, 0.0], [0.05, 0.0, h], [0.0, 0.0, h / 2], [0.45, 0.0, 2 * h]])
        n = np.array([[0.0, 0.0, 1.0]] * 4)
        n[2] = [1, 0, 0]
        out = contact_targets(grids, np.arange(4), x, n, 20 * n, stair_tiles=np.array([True]))
        assert out["label_ok"].tolist() == [[True, True, False, True]]


def test_plane_three_points_and_degenerate():
    from s10_locomotion.ground_study.data import support_plane

    points = np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.2], [1.0, 1.0, 0.2]]] * 4)
    points[0, 3] = 99
    points[2, :, 1] = 0.0
    mask = np.array([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 0]], bool)
    plane, use = support_plane(points, mask, np.array([[0.0, 0.0, 1.0]] * 4))
    assert use.tolist() == [True, True, False, False]
    np.testing.assert_allclose(plane[use], np.array([[-0.2, 0.0, 1.0]] * 2) / np.sqrt(1.04), atol=1e-7)


def test_transfer_lateral_schedules_and_contact_boundaries():
    from s10_locomotion.ground_study.online_scene import sample_command
    from s10_locomotion.ground_study.online_stream import exposure

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        motion = torch.arange(1024) % 6
        cmd, _ = sample_command(motion, torch.zeros_like(motion), walking=True)
    side = cmd[:, 1] != 0
    assert side.sum() > 0 and (cmd[side][:, [0, 2]] == 0).all()
    assert (cmd.abs() <= torch.tensor([1.0, 0.25, 0.8])).all()
    assert not cmd[motion == 3].any()
    a, b = synthetic(3), synthetic(3, STEPS)
    a["command"] = np.zeros((STEPS, 3, 3))
    a["command"][:, 0, 1] = 0.20
    counts = exposure(a, a["label_ok"], a["valid"])
    assert counts["command/lateral"] == STEPS and counts["command/stop"] == 2 * STEPS
    windows = Windows(3, 42, expanded=True)
    a["load"][-1, 0, 0] = 0
    b["load"][0, 1, 1] = 0
    b["step"][:, 1] -= STEPS
    b["load"][0, 2, 2] = 0
    b["agree"][0, 2, 2] = False
    windows.build(a)
    windows.build(b)
    assert windows.totals["contact_loss"] == windows.totals["contact_onset"] == 1
