"""실제 RSL-RL Logger의 출력·기록 분리를 검사합니다. 학습/환경은 실행하지 않습니다."""

import copy
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.utils.logger import Logger

from s10_locomotion.training_logging import configure_training_console


def logger():
    result = Logger(
        log_dir=None,
        cfg={"algorithm": {}, "num_steps_per_env": 24},
        env_cfg={},
        num_envs=2,
        is_distributed=False,
        gpu_world_size=1,
        gpu_global_rank=0,
        device="cpu",
    )
    records = []
    result.writer = SimpleNamespace(add_scalar=lambda *args: records.append(args))
    result.ep_extras = [
        {
            "Episode_Reward/track_lin_vel_xy_exp": 1.23,
            "Episode_Reward/posture": -0.04,
            "Episode_Termination/illegal_contact": 0.1,
            "Metrics/base_velocity/error_vel_xy": 0.2,
            "Metrics/base_velocity/turn_tracking_pass": 0.6,
            "Metrics/base_velocity/fl_swing_clearance": 0.05,
            "Curriculum/forward_speed/forward/speed_stage": 2.0,
            "Curriculum/forward_speed/forward/terrain_stage": 1.0,
            "Curriculum/forward_speed/disturbance_progress": 0.3,
            "Curriculum/forward_speed/forward/slope/tracking_fraction": 0.7,
            "Curriculum/forward_speed/forward/terrain_exposure": 0.9,
        }
    ]
    result.rewbuffer.append(12.3)
    result.lenbuffer.append(450)
    return result, records


def log(result):
    result.log(
        it=1,
        start_it=0,
        total_it=5000,
        collect_time=0.2,
        learn_time=0.1,
        loss_dict={"surrogate": 0.2, "velocity_rollout_rmse_x": 0.1, "velocity_rollout_bias_x": 0.02},
        learning_rate=0.001,
        action_std=torch.ones(16),
        rnd_weight=None,
    )


def test_console_reduces_rows_preserves_original_format_and_all_tensorboard_records(capsys):
    full, full_records = logger()
    reduced, reduced_records = logger()
    original_extras = copy.deepcopy(reduced.ep_extras)
    original_method = Logger.log
    log(full)
    original_output = capsys.readouterr().out
    configure_training_console(reduced)
    configure_training_console(reduced)  # 중복 연결도 한 번만 적용합니다.
    log(reduced)
    output = capsys.readouterr().out
    assert Logger.log is original_method
    assert full_records == reduced_records
    assert len(output.splitlines()) < len(original_output.splitlines())
    for line in output.splitlines(keepends=True):
        assert line in original_output
    for required in (
        "Learning iteration 1/5000",
        "Mean reward:",
        "Mean episode length:",
        "Steps per second:",
        "Mean surrogate loss:",
        "Mean velocity_rollout_rmse_x loss:",
        "ETA:",
        "Episode_Reward/track_lin_vel_xy_exp:",
        "Episode_Reward/posture:",
        "Episode_Termination/illegal_contact:",
        "Metrics/base_velocity/turn_tracking_pass:",
        "Curriculum/forward_speed/forward/speed_stage:",
        "Curriculum/forward_speed/forward/terrain_stage:",
    ):
        assert required in output
    for hidden in (
        "fl_swing_clearance",
        "forward/slope/tracking_fraction",
        "forward/terrain_exposure",
        "velocity_rollout_bias_x",
    ):
        assert hidden not in output
        assert any(hidden in entry[0] for entry in reduced_records)
    assert full.ep_extras == reduced.ep_extras == []  # 원래 logger의 버퍼 정리도 유지합니다.
    assert set(original_extras[0]) <= {entry[0] for entry in reduced_records}
    # 다른 인스턴스는 필터링되지 않습니다.
    full.ep_extras = original_extras
    log(full)
    assert "fl_swing_clearance" in capsys.readouterr().out


def test_logger_errors_are_not_suppressed():
    result, _ = logger()
    configure_training_console(result)
    with pytest.raises(TypeError):
        result.log(unknown_argument=True)


@pytest.mark.parametrize("revision", (8, 9, 10))
def test_training_entrypoint_selects_console_only_for_current_version(monkeypatch, revision):
    import s10_locomotion.training as training
    from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v9 import S10Stage1DriveV9TeacherPPORunnerCfg

    instance, _ = logger()
    monkeypatch.setattr(training, "V8TrainingRunner", lambda *args, **kwargs: SimpleNamespace(logger=instance))
    env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=SimpleNamespace(stage1_revision=revision)))
    runner = training.create_training_runner(env, S10Stage1DriveV9TeacherPPORunnerCfg())
    assert getattr(runner.logger, "_s10_console_selected", False) is (revision in (9, 10))


def test_v10_console_keeps_rewards_and_full_tensorboard_but_only_changed_stages(capsys):
    full, full_records = logger()
    compact, compact_records = logger()
    original = copy.deepcopy(compact.ep_extras)
    log(full)
    original_output = capsys.readouterr().out
    configure_training_console(compact, revision=10)
    log(compact)
    first = capsys.readouterr().out
    assert full_records == compact_records
    assert "forward/speed_stage:" in first
    assert "forward/terrain_stage:" in first
    assert "Episode_Reward/posture:" in first
    assert "Episode_Termination/illegal_contact:" in first
    assert all(line in original_output for line in first.splitlines(keepends=True))
    compact.ep_extras = copy.deepcopy(original)
    log(compact)
    unchanged = capsys.readouterr().out
    assert "Curriculum/" not in unchanged
    # 강등도 변화이므로 0으로 되돌아가는 줄을 숨기지 않습니다.
    compact.ep_extras = copy.deepcopy(original)
    compact.ep_extras[0]["Curriculum/forward_speed/forward/speed_stage"] = 0.0
    log(compact)
    assert "forward/speed_stage:" in capsys.readouterr().out


def test_v10_does_not_recollect_stale_reset_metrics_and_keeps_reward_accounting():
    result, _ = logger()
    result.ep_extras = []
    configure_training_console(result, revision=10)
    extras = {"log": {"Episode_Reward/posture": -0.2}}
    for step in range(3):
        result.process_env_step(torch.ones(2), torch.tensor([0, int(step == 0)]), extras)
    assert result.ep_extras == [extras["log"]]
    assert "log" in extras  # 공유 env extras를 수정하지 않습니다.
    fresh = {"log": {"Episode_Reward/posture": -0.2}}
    result.process_env_step(torch.ones(2), torch.tensor([0, 1]), fresh)
    assert len(result.ep_extras) == 2
    assert list(result.lenbuffer)[-1] == 3


def test_v10_repeats_last_console_metrics_without_recording_stale_tensorboard_samples(capsys):
    result, records = logger()
    configure_training_console(result, revision=10)
    log(result)
    first = capsys.readouterr().out
    first_reward = next(line for line in first.splitlines() if "Episode_Reward/posture:" in line)
    records.clear()

    # 새로운 종료가 없는 회차도 동일한 서식의 마지막 통계를 표시합니다.
    log(result)
    repeated = capsys.readouterr().out
    assert first_reward in repeated.splitlines()
    assert "Metrics/base_velocity/turn_tracking_pass:" in repeated
    assert "Episode_Termination/illegal_contact:" in repeated
    assert "Curriculum/" not in repeated
    assert not any(key.startswith(("Episode_Reward/", "Metrics/", "Episode_Termination/")) for key, *_ in records)
    assert result.ep_extras == []

    # 다음 종료 통계가 오면 표시값도 교체합니다.
    result.ep_extras = [{"Episode_Reward/posture": -0.25}]
    log(result)
    changed = capsys.readouterr().out
    assert "-0.2500" in changed
    assert first_reward not in changed.splitlines()
    log(result)
    assert "-0.2500" in capsys.readouterr().out

    # 새 로거에 아직 종료 통계가 없으면 값을 만들어 출력하지 않습니다.
    empty, _ = logger()
    empty.ep_extras = []
    configure_training_console(empty, revision=10)
    log(empty)
    assert "Episode_Reward/" not in capsys.readouterr().out


@pytest.mark.parametrize("revision", (10, 101, 11))
def test_posture_rows_are_visible_only_for_v11_without_changing_tensorboard(revision, capsys):
    result, records = logger()
    full, full_records = logger()
    values = {
        "Metrics/base_velocity/posture_stop_geometry_x_error_m": 0.12,
        "Metrics/base_velocity/posture_stop_stance_length_m": 0.22,
        "Metrics/base_velocity/posture_stop_geometry_pass": 0.0,
        "Metrics/base_velocity/posture_stop_posture_pass": 0.0,
        "Metrics/base_velocity/posture_stop_wheel_pass": 0.02,
        "Metrics/base_velocity/posture_stop_relative_wheel_radps": 0.4,
    }
    result.ep_extras[0].update(values)
    full.ep_extras[0].update(values)
    log(full)
    capsys.readouterr()
    configure_training_console(result, revision=revision)
    log(result)
    output = capsys.readouterr().out
    assert records == full_records
    assert "Episode_Reward/posture:" in output
    assert ("posture_stop_geometry_x_error_m:" in output) == (revision == 11)
    assert "posture_stop_relative_wheel_radps:" not in output
