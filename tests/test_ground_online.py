"""CPU-only contract checks with synthetic arrays. No physics, policy or optimizer updates."""

import numpy as np
import pytest
import torch

from s10_locomotion.ground_study.data import TERRAINS, window
from s10_locomotion.ground_study.features import features
from s10_locomotion.ground_study.geometry import contact_targets, heights
from s10_locomotion.ground_study.online import Learners, final_report, snapshot
from s10_locomotion.ground_study.online_scene import (
    MOTIONS,
    ROUNDS,
    TRAIN_TILES,
    TRAIN_VARIANTS,
    bank,
    choose_tiles,
    held_out_schedule,
    sample_command,
    spawn,
    split_size,
)
from s10_locomotion.ground_study.online_stream import HISTORY, STEPS, Capture, Windows, check_labels, perturb

pytestmark = pytest.mark.unit


def synthetic(n, start=0):
    shape = (STEPS, n)
    s = np.zeros((*shape, 34))
    s[..., 2] = -1
    s[..., 3] = np.arange(start, start + STEPS)[:, None] + 100 * np.arange(n)
    s[..., 6:18] = [0, -0.5, 1] * 2 + [0, 0.5, -1] * 2
    return dict(
        sensor=s,
        command=np.zeros((*shape, 2)),
        step=np.broadcast_to(np.arange(start + 1, start + STEPS + 1)[:, None], shape).copy(),
        normal=np.broadcast_to([0.0, 0.0, 1.0], (*shape, 4, 3)).copy(),
        load=np.full((*shape, 4), 5.0),
        label_ok=np.ones((*shape, 4), bool),
        sloped=np.zeros((*shape, 4), bool),
        valid=np.ones(shape, bool),
        tile=np.zeros(shape, int),
        mode=np.zeros(shape, int),
        motion=np.zeros(shape, int),
        pushed=np.zeros(shape, bool),
        noise=np.zeros(shape),
        actor_noise=np.zeros(shape),
        explored=np.zeros(shape, bool),
        agree=np.ones((*shape, 4), bool),
        error=np.zeros((*shape, 4)),
    )


def test_split_spawns_and_shared_mesh():
    cases = bank(7123)
    assert len({c["sample_seed"] for c in cases}) == (TRAIN_VARIANTS + 2 * ROUNDS) * len(TERRAINS)
    assert {
        (np.sign(s["angle"]), s["side"]) for c in cases[:TRAIN_TILES] if (s := c["surface"])["kind"] == "patch"
    } == {(-1, 1), (1, 1), (-1, -1), (1, -1)}
    for n in (64, 512, 1024):
        ids = torch.arange(n)
        tiles = choose_tiles(ids, n, 0)
        k = split_size(n)
        assert (tiles[:k] >= TRAIN_TILES).all()
        assert not set(tiles[:k].tolist()).intersection(tiles[k : 2 * k].tolist())
        assert (tiles[2 * k :] < TRAIN_TILES).all()
        other = choose_tiles(ids, n, 1)
        assert (other[2 * k :] < TRAIN_TILES).all()
        assert not set(tiles[: 2 * k].tolist()).intersection(other[: 2 * k].tolist())
        assert (other[: 2 * k] == tiles[: 2 * k] + len(TERRAINS)).all()
    grids = torch.tensor(np.stack([heights(c["surface"], c["sample_seed"]) for c in cases]))
    offset, yaw = spawn(grids, tiles)
    assert torch.isfinite(offset).all() and torch.isfinite(yaw).all()
    # Two worlds share a grid and the empty third world still gets four slots.
    g = np.zeros((2, 161, 81))
    g[0] = 1
    normals = np.array([[0.0, 0.0, 1.0]] * 2)
    rows = contact_targets(g, np.array([1, 7]), np.zeros((2, 3)), normals, 5 * normals, tile_ids=np.array([1, 1, 0]))
    assert rows["label_ok"].shape == (3, 4)
    assert rows["label_ok"][0, 1] and rows["label_ok"][1, 3] and not rows["label_ok"][2].any()


def test_schedules_and_action_ownership():
    ids = torch.arange(split_size(512) * 2)
    choices, noise = held_out_schedule(ids, 512)
    for tile in torch.unique(choose_tiles(ids, 512, 0)):
        here = choose_tiles(ids, 512, 0) == tile
        assert set(choices[here].tolist()) == set(range(len(MOTIONS)))
        assert noise[here].sum() == 3
    motion = torch.arange(len(MOTIONS)).repeat(30)
    for phase, stopped in enumerate(([2, 3, 4], [1, 3, 4, 5], [2, 3, 4])):
        cmd, duration = sample_command(motion, torch.full_like(motion, phase))
        assert torch.equal(cmd.abs().sum(1) == 0, torch.isin(motion, torch.tensor(stopped)))
        assert (cmd.abs() <= torch.tensor([1.5, 0.0, 1.0])).all()
        assert (duration >= 1.2).all()
    original = torch.ones(4, 16)
    out = perturb(
        original,
        torch.tensor([0.05, 0.05, 0.05, 0.0]),
        torch.tensor([False, False, True, False]),
        torch.tensor([False, True, True, False]),
        torch.Generator().manual_seed(1),
    )
    assert torch.equal(out[2:], original[2:])
    assert torch.equal(out[1, 12:], original[1, 12:])
    assert (out[1, :12] != 1).any() and (out[0, 12:] != 1).any()
    assert torch.equal(original, torch.ones_like(original))


def test_reset_and_history_carry():
    chunks = Windows(4, 11)
    first = synthetic(4)
    first["valid"][-2, 1] = False
    first["tile"][:, 2] = TRAIN_TILES
    first["noise"][:, 3] = 1
    initial = chunks.build(first)
    assert len(initial["ids"]) == 13
    np.testing.assert_allclose(
        initial["x"][HISTORY - 1 : HISTORY - 1 + STEPS], features(first["sensor"][:, 0], 0, 123)["x"], atol=1e-6
    )
    next_batch = synthetic(4, STEPS)
    next_batch["noise"][:, 3] = 1
    nxt = chunks.build(next_batch)
    hist = window(nxt, nxt["ids"], HISTORY).reshape(-1, HISTORY, 65)
    # World 1 resumed with one valid frame. World 2 just left the reserved split.
    assert len(hist) == 24 + 6 + 5 + 24
    assert hist[0, :, 3].tolist() == list(range(5, 25))
    assert hist[24, :, 3].tolist() == list(range(123, 143))
    assert hist[30, :, 3].tolist() == list(range(224, 244))
    # Noise on a measurement is not redrawn when overlapping windows are produced.
    assert torch.equal(hist[-24, :19], initial["x"][-19:])
    assert torch.equal(hist[-24, 1:], hist[-23, :19])
    assert np.isfinite(nxt["x"].numpy()).all()


def test_no_targets_as_features_or_cross_split_statistics():
    a, b = synthetic(3), synthetic(3)
    for sample in (a, b):
        sample["tile"][:, 0] = TRAIN_TILES
    b["sensor"][:, 0, 7] = 4
    b["normal"][:] = [0.0, 1.0, 0.0]
    b["load"][:] = 0
    x, y = [Windows(3, 101).build(batch) for batch in (a, b)]
    assert torch.equal(window(x, x["ids"], HISTORY), window(y, y["ids"], HISTORY))
    assert not torch.equal(x["target"], y["target"])
    check_labels(a)
    with pytest.raises(RuntimeError):
        check_labels(b)


def test_step_metrics_count_loaded_wheels_only():
    b = synthetic(2)
    b["tile"][:, 0] = TERRAINS.index("step")
    b["sloped"][:, 0, :2] = True
    b["label_ok"][:, 0, 0] = False
    w = Windows(2, 1)
    w.build(b)
    assert w.totals["slope_gt3deg/step"] == 5 and w.totals["loaded/step"] == 15
    assert w.totals["slope_gt3deg/flat"] == 0
    assert w.totals["episodes_with/step"] == 1
    b["step"] += STEPS
    w.build(b)
    assert w.totals["episodes_with/step"] == 1
    b["step"] -= STEPS
    b["mode"][:] = 3
    w.build(b)
    assert w.totals["episodes_with/step"] == 2
    assert w.totals["episodes_with/Recovery"] == 2


def test_capture_and_serialization_without_updates(tmp_path):
    b = synthetic(64)
    b["tile"][:] = choose_tiles(torch.arange(64), 64, 0).numpy()
    b["valid"][12, 0] = False
    capture = Capture(64, 15)
    capture.add(b, STEPS)
    sets, coverage = capture.finish()
    assert coverage["val"]["episodes"] == 17 and coverage["test"]["episodes"] == 18
    assert len(sets["test"]["ids"]) == 18 * 2 * (STEPS - HISTORY + 1)
    learner = Learners("cpu", 1)
    learner.calibrate([Windows(64, 42).build(b)])
    plan = dict(version=1, task="synthetic", sha256="x", num_envs=64, seed=15, steps=24, history=20, capture_steps=24)
    # Synthetic random models, no learning or access to existing checkpoints.
    learner.validate(sets["val"], 1, plan, tmp_path)
    assert all(snapshot(tmp_path / f"{m}.pt", m)["best_iteration"] == 1 for m in "CDE")
    target = tmp_path / "new"
    target.mkdir()
    other = Learners("cpu", 5)
    assert other.restore(tmp_path / "last.pt", plan, target) == 1
    assert torch.equal(learner.mean, other.mean)
    with pytest.raises(ValueError, match="sha256"):
        other.restore(tmp_path / "last.pt", dict(plan, sha256="different"), target)
    report = final_report(sets["test"], other.best, learner.best, "test")
    assert all(f"offline-{m}" in report for m in "CDE") and "iteration 1" in report and "Recovery" in report


@pytest.mark.parametrize("version", [23, 24])
def test_scene_configuration_and_reset_without_physics(monkeypatch, version):
    from types import SimpleNamespace

    from s10_locomotion.baseline_runner import control_contract
    from s10_locomotion.ground_study.online_scene import configure
    from s10_locomotion.stop_recovery_evaluation import prepare
    from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import SensorControlCommand

    n = 64
    args = SimpleNamespace(task=f"Research-S10-Stage1V{version}-Drive", checkpoint=None, seed=17, num_envs=n)
    cfg, _ = prepare(args)
    before = control_contract(cfg)
    grids = configure(cfg, args)
    assert before == control_contract(cfg)
    assert cfg.events.randomize_actuator_gains and cfg.events.randomize_rigid_body_material
    assert cfg.observations.policy.enable_corruption
    assert len(grids) == 90 and cfg.episode_length_s == 14
    terrain = SimpleNamespace(
        terrain_types=torch.zeros(n, dtype=torch.long),
        env_origins=torch.zeros(n, 3),
        terrain_origins=torch.rand(1, len(grids), 3),
    )

    class Scene(dict):
        pass

    scene = Scene()
    scene.terrain = terrain
    default = torch.zeros(n, 7)
    default[:, 6] = 1
    result = {}
    scene["robot"] = SimpleNamespace(
        data=SimpleNamespace(default_root_pose=default, default_root_vel=torch.zeros(n, 6)),
        write_root_pose_to_sim_index=lambda **kw: result.update(kw),
        write_root_velocity_to_sim_index=lambda **kw: result.update(kw),
    )
    env = SimpleNamespace(device="cpu", num_envs=n, scene=scene, common_step_counter=0)
    reset = cfg.events.randomize_reset_base.func
    reset.__call__(SimpleNamespace(), env, slice(None), {}, {})
    assert torch.allclose(result["root_pose"][:, 3:].norm(dim=1), torch.ones(n))
    assert torch.equal(terrain.env_origins, terrain.terrain_origins[0, terrain.terrain_types])

    def fake_init(self, cfg, env):
        self._env = env
        self.command_counter = torch.zeros(n, dtype=torch.long)
        self.stop = torch.zeros(n, dtype=torch.bool)
        self.time_left = torch.zeros(n)
        self.requested = torch.zeros(n, 3)

    monkeypatch.setattr(SensorControlCommand, "__init__", fake_init)
    monkeypatch.setattr(SensorControlCommand, "reset", lambda term, ids: term._resample_command(ids))
    cmd = cfg.commands.base_velocity.class_type(cfg.commands.base_velocity, env)
    cmd.reset()
    assert (cmd.time_left > 0).all()
    assert not cmd.probe_std[:36].any() and cmd.sensor_noise_factor[:36].sum() == 18
    assert set(cmd.motion[:36].tolist()) == set(range(len(MOTIONS)))
    env.common_step_counter = 600
    reset.__call__(SimpleNamespace(), env, torch.tensor([0, 1]), {}, {})
    cmd.reset(torch.tensor([0, 1]))
    assert (terrain.terrain_types[:2] >= TRAIN_TILES + len(TERRAINS)).all()


def test_history_rejects_missing_step_tile_change_and_hidden_reset():
    w = Windows(5, 33)
    w.build(synthetic(5))
    b = synthetic(5, STEPS)
    b["step"][:, 0] += 1
    b["step"][:, 1] -= STEPS
    b["tile"][:, 2] += 1
    b["noise"][:, 3] = 1.0
    b["valid"][0, 4] = False
    b["sensor"][0, 4] = np.nan
    d = w.build(b)
    hist = window(d, d["ids"], HISTORY).reshape(-1, HISTORY, 65)
    assert len(hist) == 24 and torch.isfinite(hist).all()
    assert hist[0, 0, 3] == 24 and hist[5, 0, 3] == 124 and hist[10, 0, 3] == 224
    assert hist[-4, 0, 3] == 425
    assert w.totals["discontinuities"] == 4


def test_air_edge_and_disagreement_masks_and_gradients():
    from s10_locomotion.ground_study.learn import objective, predict

    b = synthetic(1)
    # Normal, just unloaded, loaded ambiguous ridge, sensor disagreement.
    b["load"][:] = [5.0, 3.0, 6.0, 8.0]
    b["agree"][:] = [True, True, True, False]
    b["label_ok"][:] = [True, False, False, True]
    d = Windows(1, 4).build(b)
    ids = d["ids"][:1]
    assert d["ok"][ids].tolist() == [[True, False, False, False]]
    assert d["contact_ok"][ids].tolist() == [[True, True, True, False]]
    assert d["contact"][ids].tolist() == [[True, False, True, True]]
    d["target"][ids, 1:] = torch.nan
    for model, width in zip("CDE", (12, 8, 20), strict=True):
        raw = torch.full((1, width), 0.15, requires_grad=True)
        loss = objective(predict(model, raw, d, ids), d, ids)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()
        dims = 3 if model == "C" else 2
        assert raw.grad[0, :dims].abs().sum() > 0
        assert not raw.grad[0, dims : 4 * dims].any()
        if model == "E":
            assert not raw.grad[0, 10:16].any()
            # BCE must prefer flight on wheel 1 and contact on wheel 2.
            assert raw.grad[0, 17] > 0 and raw.grad[0, 18] < 0 and raw.grad[0, 19] == 0


def test_multi_contact_rejects_ambiguous_edge_only():
    from s10_locomotion.ground_study.geometry import triangle

    g = heights(dict(kind="ridge", angle=14), 11)[None]
    xy = np.array([[0.02, -0.04], [0.02, 0.04], [0.02, 0.04], [0.04, 0.07]])
    h, n = triangle(g, np.zeros(4, int), xy)
    labels = contact_targets(g, np.array([0, 0, 1, 1]), np.c_[xy, h], n, n * 5)
    assert np.allclose(labels["load"][0, :2], 10.0)
    assert labels["label_ok"].tolist() == [[False, True, False, False]]


def test_same_batch_three_heads_and_no_unlabelled_weight_decay(monkeypatch):
    # Intercept optimizer calls. No parameters may change during this test.
    groups = {m: [] for m in "CDE"}
    learners = Learners("cpu", 21)
    for model, net in learners.nets.items():
        net.register_forward_pre_hook(lambda mod, args, m=model: groups[m].append(args[0].clone()))
        monkeypatch.setattr(learners.optim[model], "step", lambda: None)
    w = Windows(24, 94)
    initial = w.build(synthetic(24))
    learners.calibrate([initial])
    d = w.build(synthetic(24, STEPS))
    losses = learners.update(d)
    assert set(losses) == set("CDE")
    assert len(groups["C"]) == 2
    for name in "DE":
        assert all(torch.equal(c, other) for c, other in zip(groups["C"], groups[name], strict=True))
    d["ok"].zero_()
    d["contact"].zero_()
    assert list(learners.update(d)) == ["E"]


def test_held_out_two_rounds_never_mix_worlds_or_history():
    from s10_locomotion.ground_study.online_scene import CAPTURE_STEPS, ROUND_STEPS

    n = 64
    capture = Capture(n, 22)
    ids = torch.arange(n)
    for start in range(0, CAPTURE_STEPS, STEPS):
        b = synthetic(n, start)
        for i in range(STEPS):
            frame = start + i
            wave = int(frame >= ROUND_STEPS)
            b["step"][i] = frame + 1 - wave * (ROUND_STEPS + 1)
            b["tile"][i] = choose_tiles(ids, n, wave)
            b["motion"][i], b["actor_noise"][i] = held_out_schedule(ids, n, wave)
            if frame == ROUND_STEPS:
                b["valid"][i] = False
                b["sensor"][i] = np.nan
        capture.add(b, min(STEPS, CAPTURE_STEPS - start))
    data, coverage = capture.finish()
    for split, subset in data.items():
        assert coverage[split]["rounds"] == 2 and coverage[split]["episodes"] == 36
        assert coverage[split]["actor_noisy_frames"] == 18 * (ROUND_STEPS - HISTORY + 1)
        endpoints = subset["ids"]
        assert torch.equal(subset["episode"][endpoints], subset["episode"][endpoints - HISTORY + 1])
        assert torch.isfinite(subset["x"]).all()
    assert not set(data["val"]["episode"].tolist()).intersection(data["test"]["episode"].tolist())


def test_holdout_grid_and_noise_cross_over():
    from types import SimpleNamespace

    from s10_locomotion.ground_study.online_scene import ROUND_STEPS, episode_timeout

    ids = torch.arange(512)
    a, clean = held_out_schedule(ids, 512, 0)
    b, noisy = held_out_schedule(ids, 512, 1)
    assert torch.equal(a, b) and (clean != noisy).all()
    term = SimpleNamespace(timeout_steps=torch.full_like(ids, 650))
    env = SimpleNamespace(
        num_envs=512,
        common_step_counter=ROUND_STEPS + 1,
        episode_length_buf=ids.clone(),
        command_manager=SimpleNamespace(get_term=lambda name: term),
    )
    due = episode_timeout(env)
    assert due[:108].all() and not due[108:].any()
    env.common_step_counter += 1
    assert not episode_timeout(env).any()


def test_repeated_ramps_have_ground_and_both_slope_signs():
    from s10_locomotion.ground_study.geometry import triangle

    g = heights(dict(kind="step", height=0.04, pitch_m=1.2), 1)[None]
    xy = np.array([[0.05, 0], [0.5, 0], [1.25, 0], [-1.15, 0]])
    h, n = triangle(g, np.zeros(4, int), xy)
    np.testing.assert_allclose(h, [0.02, 0.04, 0.02, 0.02])
    assert n[0, 0] < 0 and n[2, 0] > 0 and n[3, 0] > 0 and abs(n[1, 0]) < 1e-6
    patch = heights(dict(kind="patch", angle=10, side=1, pitch_m=1.4), 33)[None]
    h, _ = triangle(patch, np.zeros(4, int), np.array([[0.3, 0.2], [0.3, -0.2], [1.7, 0.2], [1.7, -0.2]]))
    assert h[0] > 0 and h[1] == 0 and h[2] == 0 and h[3] > 0


def test_full_hold_thins_endpoints_not_their_history():
    w = Windows(10, 23)
    samples = 0
    for i in range(8):
        b = synthetic(10, STEPS * i)
        b["mode"][:] = 4
        d = w.build(b)
        hist = window(d, d["ids"], HISTORY).reshape(-1, HISTORY, 65)
        assert (hist[:, :, 3].diff(dim=1) == 1).all()
        samples += len(hist)
    assert 0 < samples < w.totals["eligible"]
    assert w.totals["mode/Full Holding"] == samples


def test_driver_separates_training_calibration_selection_and_final_test(tmp_path):
    import json
    from types import SimpleNamespace

    from s10_locomotion.ground_study.online import collect_and_fit
    from s10_locomotion.ground_study.online_scene import CAPTURE_STEPS, ROUND_STEPS

    n = 64
    reserved = 2 * split_size(n)
    table = [choose_tiles(torch.arange(n), n, w).numpy() for w in range(2)]

    def frames():
        for start in range(0, 34 * STEPS, STEPS):
            b = synthetic(n, start)
            for j in range(STEPS):
                i = start + j
                row = {k: v[j] for k, v in b.items()}
                wave = int(i >= ROUND_STEPS)
                row["step"][:reserved] = i + 1 - wave * (ROUND_STEPS + 1)
                row["tile"][:reserved] = table[wave][:reserved]
                row["tile"][reserved:] = table[0][reserved:]
                row["valid"][:reserved] = i != ROUND_STEPS
                # Sentinel outside the range of training measurements.
                row["sensor"][:reserved, 3] = -100
                yield row

    class Audit:
        mean = None
        best = {}
        seen = 0

        def calibrate(self, raw):
            assert len(raw) == 17
            assert all((r["x"][r["ids"], 3] > 0).all() for r in raw)
            self.mean = True

        def update(self, d):
            self.seen += 1
            assert (d["x"][d["ids"], 3] > 0).all()
            return {}

        def validate(self, val, iteration, plan, root, rescore):
            assert iteration == 34 and not rescore
            self.val_ids = set(val["episode"].tolist())
            assert (val["x"][:, 3] < 0).all()
            return {"C": 1.0, "D": 1.0, "E": 1.0}

    auditor = Audit()
    args = SimpleNamespace(num_envs=n, output=tmp_path, seed=13, iterations=34, eval_every=100)
    test = collect_and_fit(SimpleNamespace(read=frames().__next__), auditor, args, {"capture_steps": CAPTURE_STEPS}, 0)
    assert auditor.seen == 34
    assert not auditor.val_ids.intersection(test["episode"].tolist())
    record = json.loads((tmp_path / "run.json").read_text())
    assert record["counts"]["frames"] == (n - reserved) * 34 * STEPS
    assert "labelled_mode/Recovery" in record["missing"]["test"]
    assert record["validation"][0]["iteration"] == 34
