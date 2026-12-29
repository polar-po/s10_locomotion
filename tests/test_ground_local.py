"""J with synthetic windows and zero-step optimizers only."""

import json

import numpy as np
import pytest
import torch
from test_ground_online import synthetic

from s10_locomotion.ground_study.learn import LOCAL_MODELS, network, objective, predict
from s10_locomotion.ground_study.online import Learners, final_report, frozen_group
from s10_locomotion.ground_study.online_scene import TRAIN_TILES, choose_tiles
from s10_locomotion.ground_study.online_stream import HISTORY, STEPS, Capture, Windows

pytestmark = pytest.mark.unit


def test_local_gate_and_mask():
    raw = torch.zeros(1, 4, 4, requires_grad=True)
    with torch.no_grad():
        raw[0, :, 0] = 0.1
        raw[0, :, 2:] = torch.tensor([[2, 2], [2, -2], [-2, 2], [0, 0]])
    data = dict(
        base_b=torch.tensor([[0.0, 0.0, 1.0]]),
        roll_b=torch.tensor([1.0, 0.0, 0.0]).expand(1, 4, 3),
        side_b=torch.tensor([0.0, 1.0, 0.0]).expand(1, 4, 3),
    )
    ids = torch.tensor([0])
    out = predict("J", raw, data, ids)
    assert out["selected"].tolist() == [[True, False, False, False]]
    torch.testing.assert_close(out["normal"][0, 1:], data["base_b"].expand(3, 3))
    assert out["normal"][0, 0, 0] > 0.09
    data.update(
        ok=torch.tensor([[True, True, False, False]]),
        contact_ok=torch.tensor([[True, True, True, False]]),
        contact=torch.tensor([[True, True, False, False]]),
        target=torch.full((1, 4, 3), torch.nan),
    )
    data["target"][0, :2] = data["base_b"]
    objective(out, data, ids).backward()
    assert torch.isfinite(raw.grad).all() and not raw.grad[0, 3].any()
    assert raw.grad[0, 2, 2] > 0 and not raw.grad[0, 2, [0, 1, 3]].any()
    assert raw.grad[0, 1, 0] != 0 and raw.grad[0, 0, 3] > 0


def test_shared_channel_isolation():
    net = network("J", HISTORY)
    x = torch.zeros(2, HISTORY * 65)
    x[1, 6] = 1
    raw = net(x)
    assert raw.shape == (2, 4, 4)
    torch.testing.assert_close(raw[0, 1:], raw[1, 1:])
    assert not torch.equal(raw[0, 0], raw[1, 0])
    torch.testing.assert_close(raw[0], raw[0, :1].expand(4, 4))
    assert sum(p.numel() for p in net.parameters()) < 33000


def test_history_and_contact_boundaries():
    windows = Windows(3, 123, local=True)
    windows.build(synthetic(3))
    batch = synthetic(3, start=STEPS)
    batch["load"][:, :, 0] = 0
    batch["noise"][:, 1] = 1
    batch["step"][:, 2] -= STEPS
    data = windows.build(batch)
    # One continuing world, one new noise trajectory, and one reset world.
    rows = data["ids"] // (STEPS + HISTORY - 1)
    assert torch.bincount(rows).tolist() == [STEPS, STEPS - HISTORY + 1, STEPS - HISTORY + 1]
    assert windows.totals["contact_loss"] == 1


def test_local_history_and_resume(monkeypatch, tmp_path):
    batch = synthetic(64)
    batch["tile"][:] = choose_tiles(torch.arange(64), 64, 0).numpy()
    batch["load"][:, :, 0] = 0.0
    batch["normal"][:, :, 0] = np.nan
    batch["mode"][:] = 4
    capture = Capture(64, 17)
    capture.add(batch, STEPS)
    sets, _ = capture.finish()
    w = Windows(64, 4, local=True)
    d = w.build(batch)
    assert w.totals["retained_extra"] > 0
    assert "base_b" in d
    assert len(d["ids"]) == np.sum(batch["tile"][0] < TRAIN_TILES) * (STEPS - HISTORY + 1)
    m = Learners("cpu", 8, local=True)
    assert m.models == LOCAL_MODELS
    for opt in m.optim.values():
        monkeypatch.setattr(opt, "step", lambda: None)
    m.calibrate([d])
    assert all(np.isfinite(list(m.update(d).values())))
    plan = dict(
        version=4,
        models=list(LOCAL_MODELS),
        task="test",
        sha256="x",
        num_envs=64,
        seed=42,
        steps=STEPS,
        history=HISTORY,
    )
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    m.validate(sets["val"], 34, plan, tmp_path)
    assert np.isfinite(m.best["J"]["raw_mae"])
    m.best["J"]["raw_mae"] = np.inf
    m.validate(sets["val"], 35, plan, tmp_path)
    assert m.best["J"]["best_iteration"] == 35
    assert np.isfinite(m.best["J"]["raw_mae"])
    saved = Learners("cpu", 7, local=True)
    assert saved.restore(tmp_path / "last.pt", plan, tmp_path) == 35
    report = final_report(sets["test"], frozen_group(tmp_path), {}, "test")
    assert "J-raw" in report and "보정한 표본" in report
    assert "착지 직후" in report and "이륙 직전" in report and "선택 점수" in report
    with pytest.raises(ValueError, match="groups differ"):
        Learners("cpu", 9).restore(tmp_path / "last.pt", plan, tmp_path)
