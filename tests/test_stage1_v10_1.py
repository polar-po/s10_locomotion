"""v10_1 재생 설정·CPU 지형 생성·평가 집계 검사. 물리 환경과 정책은 실행하지 않습니다."""

import copy
import json

import numpy as np
import pytest

from isaaclab.utils import replace

from s10_locomotion.evaluation import summarize
from s10_locomotion.evaluation_compare import load_pair, locomotion_mode
from s10_locomotion.evaluation_compare import main as compare_main
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v10 import (
    S10Stage1DriveV10TeacherEnvCfg,
    S10Stage1DriveV10TeacherPPORunnerCfg,
    S10Stage1WalkV10TeacherEnvCfg,
    S10Stage1WalkV10TeacherPPORunnerCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v10_1 import (
    S10Stage1DriveV10_1TeacherEnvCfg,
    S10Stage1DriveV10_1TeacherPPORunnerCfg,
    S10Stage1WalkV10_1TeacherEnvCfg,
    S10Stage1WalkV10_1TeacherPPORunnerCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import SurfaceSpawnTerrainGenerator


@pytest.mark.parametrize("walking", (False, True))
def test_compact_map_preserves_training_map_and_matches_v10(walking):
    cls = S10Stage1WalkV10_1TeacherEnvCfg if walking else S10Stage1DriveV10_1TeacherEnvCfg
    previous_cls = S10Stage1WalkV10TeacherEnvCfg if walking else S10Stage1DriveV10TeacherEnvCfg
    original = cls()
    saved = original.scene.terrain.to_dict()
    compact = copy.deepcopy(original)
    previous = previous_cls()
    configure_compact_terrain(compact)
    configure_compact_terrain(previous)
    generator = compact.scene.terrain.terrain_generator
    # Playback-map change 65f82b0: six 4m cells in a 12x8m tile.
    assert generator.size == (12, 8)
    assert generator.sub_terrains["slope"].cell_size == 4.0
    assert generator.sub_terrains["slope_inv"].cell_size == 4.0
    assert generator.to_dict() == previous.scene.terrain.terrain_generator.to_dict()
    assert original.scene.terrain.to_dict() == saved
    assert original.scene.terrain.terrain_generator.size == (64, 64)
    # 실제 재생 설정으로 메시·스폰 표를 생성합니다. 물리 시뮬레이터는 생성하지 않습니다.
    generated = SurfaceSpawnTerrainGenerator(replace(generator, num_rows=1, seed=123), device="cpu")
    assert generated.flat_patches["root_spawn"].shape[:2] == (1, 4)
    assert np.isfinite(generated.terrain_mesh.vertices).all()


@pytest.mark.parametrize("walking,rate", ((False, 1e-5), (True, 2.25e-5)))
def test_finetuning_keeps_small_starting_rate_and_adaptive_kl(walking, rate):
    cls = S10Stage1WalkV10_1TeacherPPORunnerCfg if walking else S10Stage1DriveV10_1TeacherPPORunnerCfg
    previous_cls = S10Stage1WalkV10TeacherPPORunnerCfg if walking else S10Stage1DriveV10TeacherPPORunnerCfg
    cfg, previous = cls(), previous_cls()
    assert cfg.max_iterations == 500
    assert cfg.algorithm.learning_rate == rate
    assert cfg.algorithm.schedule == "adaptive"
    assert cfg.algorithm.desired_kl == previous.algorithm.desired_kl == 0.01
    assert previous.algorithm.learning_rate == 0.001
    assert previous.algorithm.schedule == "adaptive"


def test_geometry_evaluation_integrates_yaw_and_preserves_drift_measurements():
    times = np.array([4, 6, 10, 13, 14, 16], dtype=float)
    shape = (len(times), 1)
    velocity = np.zeros((*shape, 3))
    velocity[..., 2] = 0.2
    positions = np.zeros_like(velocity)
    positions[:, 0, 0] = [0, 1, 0, 0, 1, 0]
    arrays = {
        "time": times,
        "done": np.zeros(shape, bool),
        "velocity": velocity,
        "command": np.zeros_like(velocity),
        "wheel_speed": np.zeros((*shape, 4)),
        "contact": np.ones((*shape, 4), bool),
        "expected_contact": np.ones((*shape, 4), bool),
        "width": np.full((*shape, 2), 0.36),
        "q": np.zeros((*shape, 16)),
        "torque": np.zeros((*shape, 16)),
        "contact_slip": np.zeros((*shape, 4)),
        "geometry_xy_error": np.full((*shape, 4, 2), 0.01),
        "stance_length": np.full(shape, 0.45),
        "absolute_wheel_axis_speed": np.zeros((*shape, 4)),
        "root_position": positions,
    }
    result = summarize([dict(angle=0, name="stop", repeat=0, command=(0, 0, 0))], arrays)[0]
    for phase, integral in (("motion", 1.2), ("braking", 0.6)):
        assert result[phase]["yaw_rate_integral_rad"] == pytest.approx(integral)
        assert result[phase]["xy_displacement_m"] == 0
        assert result[phase]["xy_path_m"] == 2
        assert result[phase]["geometry_xy_error_mean_m"] == pytest.approx([0.01, 0.01])
    # 첫 실패 이후의 자동 reset 결과가 새 집계에 섞이지 않는지 확인합니다.
    arrays["done"][1, 0] = True
    failed = summarize([dict(angle=0, name="stop", repeat=0, command=(0, 0, 0))], arrays)[0]
    assert failed["motion"]["xy_path_m"] == 0
    assert "yaw_rate_integral_rad" not in failed["motion"]
    assert failed["braking"]["valid_samples"] == 0


def write_evaluation(directory, task, *, conditions="fixed", **overrides):
    directory.mkdir()
    case = dict(angle=0, name="stop", repeat=0, command=[0, 0, 0])
    metadata = dict(
        status="completed", task=task, cases=[case], seed=42, randomized=False, dt=0.02, conditions=conditions
    )
    metadata.update(overrides)
    (directory / "metadata.json").write_text(json.dumps(metadata))
    score = dict(velocity_mean=[0, 0, 0], front_rear_width_mean=[0.36, 0.36])
    (directory / "summary.json").write_text(json.dumps([case | dict(first_reset_s=None, motion=score, braking=score)]))


@pytest.mark.parametrize("mode", ("Drive", "Walk"))
@pytest.mark.parametrize("role", ("Teacher", "Student"))
def test_compare_accepts_teacher_student_task_suffixes(tmp_path, mode, role):
    baseline, candidate = tmp_path / "before", tmp_path / "after"
    write_evaluation(baseline, f"Research-S10-Stage1V10-{mode}-{role}", conditions="v10 gate: actual conditions")
    write_evaluation(candidate, f"Research-S10-Stage1V10_1-{mode}-{role}", conditions="v101 gate: actual conditions")
    _, rows = load_pair(baseline, candidate)
    assert len(rows) == 2
    assert locomotion_mode(f"Research-S10-Stage1V10_1-{mode}-{role}") == mode


@pytest.mark.parametrize(
    "field,value",
    (
        ("task", "Research-S10-Stage1V10_1-Walk-Teacher"),
        ("conditions", "v101 gate: changed terrain"),
        ("randomized", True),
        ("seed", 43),
        ("dt", 0.01),
        ("status", "started"),
        ("cases", []),
    ),
)
def test_compare_keeps_mode_completion_and_actual_condition_checks(tmp_path, field, value):
    baseline, candidate = tmp_path / "before", tmp_path / "after"
    write_evaluation(baseline, "Research-S10-Stage1V10-Drive-Teacher", conditions="v10 gate: actual conditions")
    options = dict(task="Research-S10-Stage1V10_1-Drive-Teacher", conditions="v101 gate: actual conditions")
    options[field] = value
    write_evaluation(candidate, **options)
    with pytest.raises(ValueError):
        load_pair(baseline, candidate)


def test_walk_comparison_plot_uses_walk_yaw_command(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.axes import Axes

    baseline, candidate, output = tmp_path / "before", tmp_path / "after", tmp_path / "comparison"
    write_evaluation(baseline, "Research-S10-Stage1V10-Walk-Teacher")
    write_evaluation(candidate, "Research-S10-Stage1V10_1-Walk-Teacher")
    lines = []
    original = Axes.axhline

    def record(self, y, *args, **kwargs):
        lines.append(y)
        return original(self, y, *args, **kwargs)

    monkeypatch.setattr(Axes, "axhline", record)
    compare_main(["--baseline", str(baseline), "--candidate", str(candidate), "--output", str(output)])
    assert -0.3 in lines
    assert 0.4 not in lines and -0.4 not in lines
    assert (output / "comparison.png").is_file()
    assert (output / "comparison.csv").is_file()
