"""v11 보상·버전 계약·초기화의 CPU 검사. 물리 환경·학습·정책 forward는 실행하지 않습니다."""

import copy
import hashlib
import inspect
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_stage1 import fake_env, tensor_view
from test_stage1_v8 import passing_summary

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.assets.stage1_model import nominal_wheel_xy
from s10_locomotion.evaluation import configure_evaluation
from s10_locomotion.evaluation_compare import comparison_conditions
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.stage1_gate import assess_capability_gate, gate_cases, validate_gate_report
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import (
    PostureDiagnosticVelocityCommand,
    progressive_curriculum,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v10_1 import (
    S10Stage1DriveV10_1TeacherEnvCfg,
    S10Stage1WalkV10_1TeacherEnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v11 import (
    S10Stage1DriveV11TeacherEnvCfg,
    S10Stage1WalkV11TeacherEnvCfg,
)
from s10_locomotion.training import (
    create_training_runner,
    curriculum_state,
    initialize_v10_1_teacher,
    initialize_v11_teacher,
    validate_curriculum_state,
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture(walking=False, count=4, revision=11):
    env, _ = fake_env(walking, count=count, advanced=True, improved=True)
    types = {
        (False, 11): S10Stage1DriveV11TeacherEnvCfg,
        (True, 11): S10Stage1WalkV11TeacherEnvCfg,
        (False, 101): S10Stage1DriveV10_1TeacherEnvCfg,
        (True, 101): S10Stage1WalkV10_1TeacherEnvCfg,
    }
    env.cfg = types[walking, revision]()
    terrain = env.scene.terrain
    terrain.cfg = env.cfg.scene.terrain
    terrain.terrain_types = torch.zeros(count, dtype=torch.long)
    terrain.terrain_origins = torch.zeros(10, 4, 3)
    terrain.env_origins = env.scene.env_origins
    data = env.scene["robot"].data
    data.root_link_pos_w = data.root_pos_w
    data.root_link_quat_w = data.root_quat_w
    data.body_link_pos_w = data.body_pos_w
    data.body_link_quat_w = tensor_view(data.root_quat_w.torch[:, None].repeat(1, 4, 1))
    data.body_link_lin_vel_w = data.body_lin_vel_w
    data.body_ang_vel_w = tensor_view(torch.zeros(count, 4, 3))
    data.body_pos_w.torch[..., :2] = torch.tensor(nominal_wheel_xy())
    env.scene["height_scanner"].data.ray_hits_w.torch[..., :2] = data.body_pos_w.torch[..., :2]
    env.scene["contact_forces"].data.net_forces_w_history.torch[..., 2] = 10
    term = PostureDiagnosticVelocityCommand(env.cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    env.episode_length_buf.zero_()
    progressive_curriculum(env, None)
    term.reset()
    term.command.zero_()
    return env, term


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("role", ("Teacher", "Student"))
def test_registered_configuration_changes_only_stop_geometry_and_diagnostics(walking, role):
    mode = "Walk" if walking else "Drive"
    old_cfg, old_runner = resolve_task_config(
        f"Research-S10-Stage1V10_1-{mode}-{role}", "rsl_rl_cfg_entry_point", overrides=()
    )
    before = old_cfg.to_dict()
    cfg, runner = resolve_task_config(f"Research-S10-Stage1V11-{mode}-{role}", "rsl_rl_cfg_entry_point", overrides=())
    cfg.validate()
    assert cfg.stage1_revision == 11
    assert cfg.commands.base_velocity.class_type is PostureDiagnosticVelocityCommand
    assert cfg.commands.base_velocity.diagnostic_prefix == "posture"
    assert cfg.actions.to_dict() == old_cfg.actions.to_dict()
    assert cfg.observations.to_dict() == old_cfg.observations.to_dict()
    assert cfg.scene.to_dict() == old_cfg.scene.to_dict()
    assert cfg.events.to_dict() == old_cfg.events.to_dict()
    assert cfg.curriculum.to_dict() == old_cfg.curriculum.to_dict()
    for name, reward in vars(cfg.rewards).items():
        previous = getattr(old_cfg.rewards, name)
        if reward is not None:
            if name == "support_width":
                assert reward.weight == previous.weight == -0.3
                assert reward.params == previous.params | {"stopped_multiplier": 2.0}
                inspect.signature(reward.func).bind(None, **reward.params)
            else:
                assert reward.to_dict() == previous.to_dict()
    assert old_cfg.to_dict() == before
    if role == "Teacher":
        assert runner.max_iterations == 5000 and runner.save_interval == 100
        assert runner.resume is False and runner.finetune_checkpoint is None
        assert runner.algorithm.learning_rate == 0.001
        previous_algorithm = old_runner.algorithm.to_dict()
        previous_algorithm["learning_rate"] = 0.001
        assert runner.algorithm.to_dict() == previous_algorithm
    configure_compact_terrain(cfg)
    # V11 uses the shared playback map changed in 65f82b0; training is unchanged.
    assert cfg.scene.terrain.terrain_generator.size == (12, 8)


@pytest.mark.parametrize("walking", (False, True))
def test_geometry_is_zero_at_nominal_pose_and_stop_only_cost_is_doubled(walking):
    env, term = fixture(walking)
    reward = env.cfg.rewards.support_width
    assert reward.func(env, **reward.params).eq(0).all()
    data = env.scene["robot"].data
    data.body_link_pos_w.torch[:, :2, 0] -= 0.14
    data.body_link_pos_w.torch[:, 2:, 0] += 0.14
    term.command[:] = torch.tensor([[0, 0, 0], [0.3, 0, 0], [0, 0, 0.4], [0.3, 0.1, -0.4]])
    env.common_step_counter += 1
    previous = (
        S10Stage1WalkV10_1TeacherEnvCfg() if walking else S10Stage1DriveV10_1TeacherEnvCfg()
    ).rewards.support_width
    baseline = previous.func(env, **previous.params)
    actual = reward.func(env, **reward.params)
    assert baseline.gt(0).all()
    torch.testing.assert_close(actual, baseline * torch.tensor([2, 1, 1, 1]))
    # 실제 접촉을 잃어도 목표 지지 위상의 위치 규제는 사라지지 않습니다.
    env.scene["contact_forces"].data.net_forces_w_history.torch.zero_()
    env.common_step_counter += 1
    torch.testing.assert_close(reward.func(env, **reward.params), actual)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("walking", (False, True))
def test_real_ground_span_relaxes_cost_but_flat_area_on_slope_tile_does_not(walking):
    env, _ = fixture(walking)
    data = env.scene["robot"].data
    data.body_pos_w.torch[:, :2, 0] -= 0.12
    data.body_pos_w.torch[:, 2:, 0] += 0.12
    reward = env.cfg.rewards.support_width
    flat = reward.func(env, **reward.params)
    env.scene.terrain.terrain_types.fill_(2)
    env.common_step_counter += 1
    torch.testing.assert_close(reward.func(env, **reward.params), flat)
    env.scene["height_scanner"].data.ray_hits_w.torch[..., 2] = torch.tensor([0.075, 0.075, -0.075, -0.075])
    env.common_step_counter += 1
    assert (reward.func(env, **reward.params) < flat).all()


def test_diagnostic_prefix_partial_reset_and_command_changes():
    old, previous = fixture(walking=True, revision=101)
    assert "v10_1_stop_geometry_pass" in previous.metrics
    assert not any(name.startswith("posture_stop_") for name in previous.metrics)
    env, term = fixture(walking=True)
    env.episode_length_buf.fill_(100)
    term.segment_age.fill_(2)
    term._update_metrics()  # stopped_multiplier는 진단 계산에 전달하지 않습니다.
    assert term.metrics["posture_stop_geometry_pass"].eq(1).all()
    term.cycle_count.fill_(5)
    term.cycle_velocity.fill_(1)
    term.reset(torch.tensor([1, 3]))
    assert term.cycle_count.tolist() == [5, 0, 5, 0]
    term.command[:] = torch.tensor([0.2, 0, 0])
    term.cycle_command[:] = torch.tensor([0.1, 0, 0])
    term.segment_age.fill_(2)
    term.gait_amplitude.fill_(1)
    term._update_metrics()
    assert term.cycle_count.eq(1).all()
    assert term.cycle_velocity.eq(0).all()
    assert old.cfg.commands.base_velocity.class_type is PostureDiagnosticVelocityCommand


def initialization_fixture(tmp_path, *, source_revision=101, target_revision=11, walking=False):
    source_env, source_term = fixture(walking, revision=101)
    source_term.sampler.speed_stage.fill_(2)
    source_term.sampler.terrain_stage.fill_(1)
    source_term.sampler.transition_stage.fill_(1)
    source_term.sampler.count.fill_(50)
    source_term.sampler.score.fill_(0.8)
    source_term.sampler.progress.fill_(0.1)
    source = curriculum_state(source_env)
    source["revision"] = source_revision
    env, term = fixture(walking, revision=target_revision)
    actor, critic = torch.nn.Linear(3, 2), torch.nn.Linear(3, 1)
    actor.register_parameter("log_std", torch.nn.Parameter(torch.tensor([-2.0, -3.0])))
    actor.register_buffer("normalization_mean", torch.ones(3))
    models = {
        "actor_state_dict": copy.deepcopy(actor.state_dict()),
        "critic_state_dict": copy.deepcopy(critic.state_dict()),
    }
    for weights in models.values():
        for value in weights.values():
            value.add_(0.25)
    saved = models | {"infos": {"s10_curriculum": source}, "iter": 699, "optimizer_state_dict": {"old": True}}
    checkpoint = tmp_path / "source.pt"
    torch.save(saved, checkpoint)
    resets = []
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-5)
    runner = SimpleNamespace(
        env=SimpleNamespace(unwrapped=env, reset=lambda: resets.append(True)),
        alg=SimpleNamespace(get_policy=lambda: actor, critic=critic, optimizer=optimizer),
        current_learning_iteration=33,
    )
    return runner, term, checkpoint, saved, resets


@pytest.mark.parametrize("source_revision,target_revision", ((10, 11), (101, 11), (10, 101)))
@pytest.mark.parametrize("walking", (False, True))
def test_transfer_preserves_models_and_stages_but_not_evaluation_windows(
    tmp_path, source_revision, target_revision, walking
):
    runner, term, checkpoint, saved, resets = initialization_fixture(
        tmp_path, source_revision=source_revision, target_revision=target_revision, walking=walking
    )
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    optimizer = copy.deepcopy(runner.alg.optimizer.state_dict())
    initialize = initialize_v11_teacher if target_revision == 11 else initialize_v10_1_teacher
    initialize(runner, checkpoint)
    for model, name in ((runner.alg.get_policy(), "actor_state_dict"), (runner.alg.critic, "critic_state_dict")):
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, saved[name][key], rtol=0, atol=0)
    assert term.sampler.speed_stage.eq(2).all()
    assert term.sampler.terrain_stage.eq(1).all()
    assert term.sampler.transition_stage.eq(1).all()
    for name in (
        "count",
        "score",
        "progress",
        "survival",
        "capability_windows",
        "regression_windows",
        "transition_windows",
    ):
        assert getattr(term.sampler, name).eq(0).all()
    assert runner.alg.optimizer.state_dict() == optimizer
    assert runner.current_learning_iteration == 0 and resets == [True]
    assert runner.actor_initialization["source_revision"] == source_revision
    assert runner.actor_initialization["sha256"] == digest == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert curriculum_state(runner.env.unwrapped)["revision"] == target_revision


@pytest.mark.parametrize("corruption", ("mode", "role", "revision", "shape", "nan", "ranges", "stage"))
def test_invalid_transfer_is_rejected_before_model_or_stage_mutation(tmp_path, corruption):
    runner, term, checkpoint, saved, resets = initialization_fixture(tmp_path)
    source = saved["infos"]["s10_curriculum"]
    if corruption == "mode":
        source["walking"] = True
    elif corruption == "role":
        source["learning_role"] = "student"
    elif corruption == "revision":
        source["revision"] = 9
    elif corruption == "shape":
        saved["critic_state_dict"]["weight"] = torch.zeros(2, 3)
    elif corruption == "nan":
        saved["actor_state_dict"]["weight"][0, 0] = torch.nan
    elif corruption == "ranges":
        source["final_ranges"][0, 1] += 1
    else:
        source["task_sampler"]["transition_stage"].fill_(4)
    torch.save(saved, checkpoint)
    before = copy.deepcopy(runner.alg.get_policy().state_dict())
    with pytest.raises(ValueError):
        initialize_v11_teacher(runner, checkpoint)
    for key, value in runner.alg.get_policy().state_dict().items():
        torch.testing.assert_close(value, before[key])
    assert term.sampler.speed_stage.eq(0).all() and not resets


def test_resume_keeps_version_boundary_and_gate_criteria():
    env, term = fixture()
    state = curriculum_state(env)
    validate_curriculum_state(env, state)
    state["revision"] = 101
    with pytest.raises(ValueError):
        validate_curriculum_state(env, state)
    configure_evaluation(env.cfg, gate_cases(False), stage1_gate=True)
    assert env.cfg.scene.terrain.terrain_generator.size == (40, 40)
    summary = passing_summary()
    for row in summary:
        for phase in ("motion", "braking"):
            row[phase]["support_fraction"] = row[phase]["terrain_exposure_fraction"] = 1
    report = assess_capability_gate(summary, "digest", False, "teacher", revision=11)
    assert report["passed"] and report["schema"] == "s10_stage1_v11_gate_1"
    validate_gate_report(report, False, "teacher", revision=11)
    with pytest.raises(ValueError):
        validate_gate_report(report, False, "teacher", revision=101)
    assert comparison_conditions("v11 gate: same terrain") == comparison_conditions("v101 gate: same terrain")
    assert comparison_conditions("v11 gate: changed terrain") != comparison_conditions("v10 gate: same terrain")
    assert term.cfg.support_profile["linear_speed_mps"] == (0.02, 0.15)


def test_batch_script_starts_fresh_for_5000_iterations_and_stops_on_drive_failure(tmp_path):
    root = Path(__file__).resolve().parents[1]
    recorded = tmp_path / "commands.jsonl"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env python3\nimport json,os,sys\n"
        'with open(os.environ["S10_TEST_COMMANDS"], "a") as f: f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
        'sys.exit(int(os.environ.get("S10_TEST_EXIT", "0")))\n'
    )
    fake_uv.chmod(0o755)
    environment = os.environ | {
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "S10_DRIVE_CHECKPOINT": "/nonexistent/old_drive.pt",
        "S10_WALK_CHECKPOINT": "/nonexistent/old_walk.pt",
        "S10_TEST_COMMANDS": str(recorded),
    }
    command = ["bash", str(root / "scripts/legacy/train_stage1_v11.sh"), "both", "teacher"]
    subprocess.run(command, env=environment, check=True)
    commands = [json.loads(line) for line in recorded.read_text().splitlines()]
    assert len(commands) == 2
    for args, mode in zip(commands, ("Drive", "Walk"), strict=True):
        assert args[args.index("--task") + 1] == f"Research-S10-Stage1V11-{mode}-Teacher"
        assert args[args.index("--max_iterations") + 1] == "5000"
        assert not any("checkpoint" in arg or "resume" in arg for arg in args)
    recorded.unlink()
    result = subprocess.run(command, env=environment | {"S10_TEST_EXIT": "7"}, check=False)
    assert result.returncode == 7
    assert len(recorded.read_text().splitlines()) == 1


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("finetune", (False, True))
def test_runner_uses_random_initialization_unless_checkpoint_is_explicit(monkeypatch, walking, finetune):
    import s10_locomotion.training as training
    import s10_locomotion.training_logging as logging

    mode = "Walk" if walking else "Drive"
    _, agent = resolve_task_config(f"Research-S10-Stage1V11-{mode}-Teacher", "rsl_rl_cfg_entry_point", overrides=())
    env, term = fixture(walking)
    calls = []

    def build(wrapped, cfg, **kwargs):
        calls.append(cfg)
        return SimpleNamespace(logger=None, current_learning_iteration=0)

    monkeypatch.setattr(training, "V8TrainingRunner", build)
    monkeypatch.setattr(logging, "configure_training_console", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "initialize_v11_teacher", lambda runner, path: calls.append(path))
    if finetune:
        agent.finetune_checkpoint = "/explicit/source.pt"
    runner = create_training_runner(SimpleNamespace(unwrapped=env), agent)
    assert calls[0]["algorithm"]["learning_rate"] == (agent.finetune_learning_rate if finetune else 0.001)
    assert calls[0]["actor"]["distribution_cfg"]["init_std"] == 0.5
    assert runner.current_learning_iteration == 0
    assert term.sampler.speed_stage.eq(0).all()
    assert term.sampler.terrain_stage.eq(0).all()
    assert term.sampler.transition_stage.eq(0).all()
    assert calls[1:] == (["/explicit/source.pt"] if finetune else [])
