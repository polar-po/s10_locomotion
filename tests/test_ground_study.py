"""No Isaac Lab calls, policy inference, GPU, or learning."""

from types import SimpleNamespace

import numpy as np
import pytest

from s10_locomotion.ground_study.collect import split_name, wheel_lookup
from s10_locomotion.ground_study.features import features, smooth
from s10_locomotion.ground_study.geometry import SIZE, cases_for, contact_targets, heights, terrain_mesh, triangle

pytestmark = pytest.mark.unit


def test_shapes_and_splits():
    records = [cases_for(42, i) for i in range(10)]
    assert len({c["sample_seed"] for r in records for c in r}) == 200
    assert [split_name(i, 10) for i in range(10)] == ["train"] * 8 + ["val", "test"]
    assert {x["profile"] for r in records for x in r} == {x["profile"] for x in records[-1]}
    cases = cases_for(42, 0, True)
    grids = np.stack([heights(c["surface"], c["sample_seed"]) for c in cases])
    z, normals = triangle(
        grids,
        np.array([0, 1, 3, 3, 5, 5, 6]),
        np.array([[0.25, 0.18], [0.25, 0.18], [0.25, 0.18], [0.25, -0.18], [0.25, 0.18], [-0.25, 0.18], [0.3, 0.1]]),
    )
    np.testing.assert_allclose(normals[[0, 5, 6]], np.tile([0, 0, 1], (3, 1)), atol=1e-7)
    np.testing.assert_allclose(normals[1], normals[4])
    np.testing.assert_allclose(normals[2, 1], -normals[3, 1])
    assert normals[2, 1] < -0.2 and normals[1, 0] < -0.2 and z[-1] > 0
    cfg = SimpleNamespace(size=SIZE, surface=cases[3]["surface"], sample_seed=42)
    meshes, _ = terrain_mesh(0, cfg)
    assert meshes[0].is_watertight
    assert meshes[0].is_winding_consistent


def test_contact_gate_uses_normal_load_not_lateral_force():
    grids = np.zeros((1, 161, 81))
    pts = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0.02], [0, 0, 0]])
    forces = np.array([[100, 0, 1], [2, 0, 5], [0, 0, 15], [6, 0, 12]])
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    normals[-1] = [0.6, 0, 0.8]
    labels = contact_targets(grids, np.arange(4), pts, normals, forces)
    assert labels["label_ok"].tolist() == [[False, True, False, False]]
    assert labels["load"][0, 0] == 1
    blank = contact_targets(grids, np.empty(0, int), pts[:0], normals[:0], forces[:0])
    assert not blank["label_ok"].any()


def test_wheel_ids_not_assumed_consecutive():
    def array(x):
        return SimpleNamespace(numpy=lambda: np.array(x))

    model = SimpleNamespace(shape_body=array([-1, 0, 2, 3, 1, 5, 4, 7, 6, 8]), body_label=list(range(9)))
    view = SimpleNamespace(
        get_attribute=lambda name, model: array([[2, 0, 1, 3], [4, 5, 6, 7]]), body_shapes=[[0], [1], [2], [3]]
    )
    robot = SimpleNamespace(_root_view=view, map_body_ids_to_backend=lambda ids: ids)
    assert wheel_lookup(model, robot, [1, 0, 2, 3], 2).tolist() == [-2, 0, 1, 3, 2, 4, 5, 7, 6, -1]


def sensor(n=40):
    return np.tile([0.0, 0.0, -1.0, 0.0, 0.0, 0.0] + [0.0, -0.5, 1.0] * 2 + [0.0, 0.5, -1.0] * 2 + [0.0] * 16, (n, 1))


def test_causal_filter_and_inputs():
    data = sensor()
    original = features(data, 1, 42)
    assert original["x"].shape == (40, 65)
    data[30:, 7] += 0.3
    future = features(data, 1, 42)
    for name in original:
        np.testing.assert_allclose(original[name][:30], future[name][:30])
    np.testing.assert_allclose(smooth(data, 0.3)[0], data[0])
    assert np.isfinite(original["x"]).all()


def test_windows_and_offline_report(tmp_path):
    import torch

    from s10_locomotion.ground_study.data import make_data, window
    from s10_locomotion.ground_study.learn import evaluate, network, objective, predict
    from s10_locomotion.ground_study.report import comparison

    cases = cases_for(1, 0)[:2]
    valid = np.ones((50, 2), bool)
    valid[36:, 0] = False
    shape = (50, 2, 4)
    folder = tmp_path / "batch"
    folder.mkdir()
    np.savez(
        folder / "episodes.npz",
        valid=valid,
        sensor=np.stack([sensor(50)] * 2, 1),
        label_ok=np.ones(shape, bool),
        load=np.full(shape, 5.0),
        mode=np.full((50, 2), 4),
        normal=np.broadcast_to([0.0, 0.0, 1.0], (*shape, 3)),
    )
    records = [dict(folder="batch", split="test", cases=cases)]
    test = make_data(tmp_path, records, "test", 20)
    assert len(test["ids"]) == 2 * (36 + 50 - 38)
    ids = test["ids"][:2]
    assert window(test, ids, 20).shape == (2, 1300)
    predictions = {}
    for model in "CDE":
        net = network(model, 20)
        result = predict(model, net(window(test, ids, 20)), test, ids)
        loss = objective(result, test, ids)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        predictions[model] = evaluate(model, net, test, 20)
    report = comparison(test, predictions, {})
    assert all(f"| 1 | {model} | 전체 |" in report for model in "ABCDE")
    assert "0/0" in report
    valid[5, 1] = False
    np.savez(
        folder / "episodes.npz",
        valid=valid,
        sensor=np.stack([sensor(50)] * 2, 1),
        label_ok=np.ones(shape, bool),
        load=np.full(shape, 5.0),
        mode=np.full((50, 2), 4),
        normal=np.broadcast_to([0.0, 0.0, 1.0], (*shape, 3)),
    )
    with pytest.raises(ValueError, match="Discontinuous"):
        make_data(tmp_path, records, "test", 20)


def test_loaded_contacts_both_shape_orders(monkeypatch):
    import sys

    import torch

    from s10_locomotion.ground_study.collect import read_contacts

    monkeypatch.setitem(sys.modules, "warp", SimpleNamespace(to_torch=lambda x: x))
    origin = np.array([[0.0, -8.0, 0.0]])
    points = torch.tensor([[0.0, -8.0, 0.0]] * 2)
    contact = SimpleNamespace(
        rigid_contact_count=torch.tensor([2]),
        rigid_contact_max=10,
        rigid_contact_shape0=torch.tensor([0, 2]),
        rigid_contact_shape1=torch.tensor([2, 1]),
        rigid_contact_point0=points,
        rigid_contact_point1=points,
        rigid_contact_normal=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]),
        force=torch.tensor([[1.0, 0.0, 40.0], [0.0, 1.0, -10.0]]),
    )
    labels = read_contacts(contact, np.array([0, 1, -2]), origin, np.zeros((1, 161, 81)))
    assert labels["label_ok"].tolist() == [[True, True, False, False]]
    assert labels["load"].tolist() == [[40.0, 10.0, 0.0, 0.0]]


def test_failed_collection_never_publishes_incomplete_dataset(monkeypatch, tmp_path):
    import json

    from s10_locomotion.ground_study.collect import run_collection
    from s10_locomotion.ground_study.data import read_manifest
    from s10_locomotion.validation import training_guard

    checkpoint = tmp_path / "mock"
    checkpoint.write_bytes(b"placeholder")
    root = tmp_path / "study"
    args = SimpleNamespace(output=root, batches=3, checkpoint=checkpoint, seed=42, task="fake", probe_only=False)
    attempted = []

    def mock_worker(command, **kwargs):
        i = int(command[command.index("--index") + 1])
        attempted.append(i)
        if i == 1 and attempted.count(1) == 1:
            return SimpleNamespace(returncode=1)
        path = root / ("probe" if i == -1 else f"batch_{i:03d}")
        (path / "episodes.npz").touch()
        (path / "summary.json").write_text(
            json.dumps(
                dict(
                    passed=True,
                    frames=50,
                    valid_normals=60,
                    contacts=63,
                    median_deg=0.01,
                    modes={},
                    cases=cases_for(42, max(0, i), probe=i == -1),
                )
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("s10_locomotion.ground_study.collect.subprocess.run", mock_worker)
    monkeypatch.setattr(training_guard, "active_training", lambda: [])
    with pytest.raises(RuntimeError, match="failed"):
        run_collection(args)
    assert not (root / "ready.json").exists()
    run_collection(args)
    assert attempted == [-1, 0, 1, 1, 2]
    assert [r["split"] for r in read_manifest(root)[1]] == ["train", "val", "test"]
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different configuration"):
        run_collection(args)


def test_shell_never_requests_ppo_after_collection_error(tmp_path):
    import os
    import shutil
    import subprocess
    from pathlib import Path

    # Disposable stand-ins for all external entry points, never invoke a trainer.
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / "scripts" / "ground_night.sh", scripts)
    (scripts / "train_stage1_v24.sh").write_text('echo "$@" > called\n')
    for name, cmd in [("screen", "exit 1"), ("uv", 'echo "$@" >> arguments\n[[ "$*" != *collect* ]] || exit 17')]:
        p = tmp_path / name
        p.write_text("#!/bin/bash\n" + cmd + "\n")
        p.chmod(0o700)
    proc = subprocess.run(
        ["bash", str(scripts / "ground_night.sh"), "night"],
        env={**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 17
    assert not (tmp_path / "called").exists()
    assert "collect" in (tmp_path / "arguments").read_text()

    (tmp_path / "uv").write_text(
        '#!/bin/bash\necho "$@ gpu=${CUDA_VISIBLE_DEVICES-unset}" >> arguments\n'
        'if [[ "$*" == *collect* ]]; then mkdir -p results/ground_v23_01\n'
        "echo ok > results/ground_v23_01/ready.json\nfi\n"
    )
    for mode in ("prepare", "night", "cpu"):
        subprocess.run(
            ["bash", str(scripts / "ground_night.sh"), mode],
            env={**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin"},
            check=True,
            capture_output=True,
            text=True,
        )
        if mode == "prepare":
            assert not (tmp_path / "called").exists()
    assert (tmp_path / "called").read_text().strip() == "5000"
    calls = (tmp_path / "arguments").read_text().splitlines()
    training = [line for line in calls if " train " in line]
    assert len(training) == 2 and all(line.endswith("gpu=") for line in training)
