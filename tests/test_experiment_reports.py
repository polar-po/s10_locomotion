"""기존 로그 요약과 runner 연결을 CPU에서 검사합니다. 학습·환경은 실행하지 않습니다."""

import csv
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from s10_locomotion import experiment_reports as reports


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(reports, "source_provenance", lambda root: {"commit": "report-only"})
    path = tmp_path / "logs" / "test_teacher" / "run"
    (path / "params").mkdir(parents=True)
    (path / "params/env.yaml").write_text("stage1_revision: 10\nlearning_role: teacher\nscene:\n  num_envs: 2\n")
    (path / "params/agent.yaml").write_text("seed: 42\nmax_iterations: 100\nshape: !!python/tuple [2, 3]\n")
    (path / "run.json").write_text(json.dumps({"task": "test-task"}))
    writer = EventFileWriter(str(path))
    for step, tag, value in (
        (0, "Train/mean_reward", 1),
        (50, "Train/mean_reward", 3),
        (99, "Train/mean_reward", 5),
        (0, "Episode_Reward/joint_acc", -0.1),
        (99, "Metrics/base_velocity/forward_tracking_pass", 0.8),
        (99, "Curriculum/forward_speed/forward/speed_stage", 2),
        (90000, "Train/mean_reward/time", 5),
    ):
        writer.add_event(
            Event(wall_time=1000 + step, step=step, summary=Summary(value=[Summary.Value(tag=tag, simple_value=value)]))
        )
    writer.close()
    (path / "model_99.pt").touch()
    return tmp_path, path


def test_export_preserves_configs_sparse_values_and_historical_provenance(run):
    root, path = run
    output = reports.export_training_report(path, root=root)
    assert {p.name for p in output.iterdir()} == {
        "summary.md",
        "final_metrics.json",
        "learning_curve.csv",
        "learning_curve.png",
        "env.yaml",
        "agent.yaml",
        "metadata.json",
    }
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["observed_final_iteration"] == 99
    assert metadata["training_provenance"] is None
    assert metadata["report_generator_source"]["commit"] == "report-only"
    assert metadata["task"] == "test-task"
    assert metadata["observed_logging_seconds"] == 99
    for name in ("env.yaml", "agent.yaml"):
        assert (output / name).read_bytes() == (path / "params" / name).read_bytes()
    metrics = json.loads((output / "final_metrics.json").read_text())["metrics"]
    assert metrics["Train/mean_reward"]["tail_mean"] == 3
    assert metrics["Train/mean_reward"]["tail_samples"] == 3
    assert metrics["Episode_Reward/joint_acc"]["last_iteration"] == 0
    with (output / "learning_curve.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[1]["Episode_Reward/joint_acc"] == ""
    assert rows[0]["Curriculum/forward_speed/forward/speed_stage"] == ""
    assert float(rows[1]["Curriculum/forward_speed/forward/speed_stage"]) == 2
    assert (output / "learning_curve.png").read_bytes().startswith(b"\x89PNG")
    before = (output / "summary.md").read_bytes()
    with pytest.raises(FileExistsError):
        reports.export_training_report(path, root=root)
    assert (output / "summary.md").read_bytes() == before


def test_missing_checkpoint_is_not_completed(run):
    root, path = run
    (path / "model_99.pt").unlink()
    output = reports.export_training_report(path, root=root, status="completed")
    assert json.loads((output / "metadata.json").read_text())["status"] == "incomplete"


def test_tail_uses_iteration_window_and_keeps_nonfinite_missing():
    result = reports._metrics({"x": [(0, 1, 0), (550, 3, 0), (999, float("nan"), 0)]}, 999, 500)
    assert result["tail_iteration_range"] == [500, 999]
    assert result["metrics"]["x"] == {
        "last_iteration": 999,
        "last_value": None,
        "tail_mean": 3,
        "tail_samples": 1,
        "nonfinite_samples": 1,
    }


def test_stop_summary_uses_middle_event_counts_and_sample_weighted_rms():
    prefix = "Metrics/base_velocity/"
    scalars = {
        prefix + "Exposure/stop_seconds": [(499, 4, 0), (500, 6, 0), (501, 9, 0), (1000, 5, 0)],
        prefix + "State/Holding/seconds": [(499, 0, 0), (500, 2, 0), (501, 5, 0), (1000, 0, 0)],
        prefix + "Stop/Events/holding_entries": [(499, 0, 0), (500, 1, 0), (501, 2, 0), (1000, 0, 0)],
        prefix + "Stop/Holding/speed_rms_mps": [(500, 0.1, 0), (501, 0.3, 0)],
        prefix + "Samples/Stop/Holding/speed_rms_mps": [(500, 9, 0), (501, 1, 0)],
        prefix + "Stop/Training/prepared_selected": [(500, 3, 0)],
        prefix + "Stop/Training/prepared_entered": [(501, 2, 0)],
        prefix + "Stop/Training/preparation_timeout": [(501, 1, 0)],
        prefix + "Stop/Training/Origin/InitialPrepared/stop_seconds": [(501, 10, 0)],
        prefix + "Stop/Training/Origin/InitialPrepared/holding_seconds": [(501, 7, 0)],
    }
    summary = "\n".join(reports._stop_progress(scalars, 1000))
    assert "| 500–999 | 15.0 | 7.0 | 3 | 미관측 / 미관측 | 0.134 |" in summary
    assert "| 1000–1000 | 5.0 | 0.0 | 0 | 미관측 / 미관측 | 미관측 |" in summary
    assert "| 500–999 | 3 / 2 / 1 |" in summary
    assert "| `Origin/InitialPrepared` | 10.0 | 7.0 | 미관측 |" in summary


@pytest.mark.parametrize(
    "error,status", [(None, "completed"), (ValueError("bad"), "failed"), (KeyboardInterrupt(), "interrupted")]
)
def test_session_flushes_and_preserves_training_exception(tmp_path, monkeypatch, error, status):
    calls = []
    monkeypatch.setattr(reports, "project_directory", lambda: tmp_path)
    monkeypatch.setattr(reports, "source_provenance", lambda root: {"commit": "training-source"})
    monkeypatch.setattr(reports, "export_training_report", lambda *args, **kw: calls.append(kw) or tmp_path)
    runner = SimpleNamespace(
        current_learning_iteration=100,
        logger=SimpleNamespace(
            log_dir=str(tmp_path), disable_logs=False, writer=SimpleNamespace(flush=lambda: calls.append("flush"))
        ),
    )

    def learn():
        with reports.training_report_session(runner, 200):
            if error:
                raise error

    if error:
        with pytest.raises(type(error)) as caught:
            learn()
        assert caught.value is error
    else:
        learn()
    assert calls[0] == "flush"
    assert calls[1]["status"] == status
    assert calls[1]["expected_final"] == 299
    provenance = json.loads((tmp_path / reports.PROVENANCE_FILE).read_text())
    assert provenance["source"]["commit"] == "training-source"
    assert provenance["start_iteration"] == 100


def test_report_failure_does_not_fail_successful_training(tmp_path, monkeypatch):
    monkeypatch.setattr(reports, "project_directory", lambda: tmp_path)
    monkeypatch.setattr(reports, "source_provenance", lambda root: {})

    def failed_export(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(reports, "export_training_report", failed_export)
    runner = SimpleNamespace(
        current_learning_iteration=0, logger=SimpleNamespace(log_dir=str(tmp_path), disable_logs=False, writer=None)
    )
    with pytest.warns(RuntimeWarning, match="학습 요약 저장 실패"), reports.training_report_session(runner, 2):
        pass


def test_runner_wraps_actual_learn_without_changing_arguments(monkeypatch):
    from s10_locomotion.training import OnPolicyRunner, S10OnPolicyRunner

    calls = []

    @contextmanager
    def session(runner, iterations):
        calls.append(("entry", iterations))
        yield
        calls.append("exit")

    monkeypatch.setattr(reports, "training_report_session", session)
    monkeypatch.setattr(
        OnPolicyRunner,
        "learn",
        lambda self, num_learning_iterations, **kw: (
            calls.append({"num_learning_iterations": num_learning_iterations, **kw}) or "result"
        ),
    )
    runner = S10OnPolicyRunner.__new__(S10OnPolicyRunner)
    assert runner.learn(12, init_at_random_ep_len=True) == "result"
    assert calls == [("entry", 12), {"num_learning_iterations": 12, "init_at_random_ep_len": True}, "exit"]
