"""v8의 관측 격리·DAgger·과제 배분·체크포인트 계약. simulator/learn 호출 금지."""

import copy
import hashlib
import json
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml
from tensordict import TensorDict
from test_stage1 import fake_env

from isaaclab.managers import ObservationTermCfg

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from s10_locomotion.evaluation import configure_evaluation
from s10_locomotion.playback import parse_args, prepare_configs
from s10_locomotion.stage1_gate import assess_gate, gate_cases, terrain_columns
from s10_locomotion.task_curriculum import TaskSampler, build_tasks
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import TaskVelocityCommand, task_curriculum
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v8 import (
    S10Stage1DriveV8StudentEnvCfg,
    S10Stage1DriveV8StudentRunnerCfg,
    S10Stage1DriveV8TeacherEnvCfg,
    S10Stage1DriveV8TeacherPPORunnerCfg,
    S10Stage1WalkV8StudentEnvCfg,
    S10Stage1WalkV8StudentRunnerCfg,
    S10Stage1WalkV8TeacherEnvCfg,
    S10Stage1WalkV8TeacherPPORunnerCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.symmetry import augment
from s10_locomotion.training import create_playback_runner, create_training_runner, preflight_student_training


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def v8_fixture(walking=False, student=False, count=4):
    env, _ = fake_env(walking, count=count, advanced=True, improved=True)
    env_type, agent_type = {
        (False, False): (S10Stage1DriveV8TeacherEnvCfg, S10Stage1DriveV8TeacherPPORunnerCfg),
        (True, False): (S10Stage1WalkV8TeacherEnvCfg, S10Stage1WalkV8TeacherPPORunnerCfg),
        (False, True): (S10Stage1DriveV8StudentEnvCfg, S10Stage1DriveV8StudentRunnerCfg),
        (True, True): (S10Stage1WalkV8StudentEnvCfg, S10Stage1WalkV8StudentRunnerCfg),
    }[walking, student]
    env.cfg = env_type()
    terrain = env.scene.terrain
    terrain.cfg = env.cfg.scene.terrain
    terrain.terrain_types = torch.zeros(count, dtype=torch.long)
    terrain.terrain_origins = torch.randn(10, 4, 3)
    terrain.env_origins = env.scene.env_origins
    term = TaskVelocityCommand(env.cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    env.episode_length_buf.zero_()
    task_curriculum(env, None)
    term.reset()
    sizes = dict(
        base_lin_vel=3,
        base_ang_vel=3,
        projected_gravity=3,
        velocity_commands=3,
        joint_pos=16,
        joint_vel=16,
        actions=16,
        height_scan=187,
        gait_phase=2,
        wheel_contacts=4,
        wheel_contact_forces=12,
    )
    terms, dims, values = {}, {}, {}
    for group in ("policy", "critic", "teacher", "velocity_target"):
        cfg = getattr(env.cfg.observations, group)
        history = cfg.history_length or 1
        terms[group] = [name for name, value in vars(cfg).items() if isinstance(value, ObservationTermCfg)]
        dims[group] = [(sizes[name] * history,) for name in terms[group]]
        values[group] = torch.randn(count, sum(size[0] for size in dims[group]))
    env.observation_manager = SimpleNamespace(active_terms=terms, group_obs_term_dim=dims)
    obs = TensorDict(values, batch_size=[count])
    obs["teacher"][:, :3] = obs["velocity_target"]
    obs["critic"] = obs["teacher"].clone()

    def reset():
        env.episode_length_buf.zero_()
        task_curriculum(env, None)
        term.reset()
        return obs, {}

    wrapped = SimpleNamespace(
        unwrapped=env,
        cfg=env.cfg,
        num_envs=count,
        num_actions=16,
        device="cpu",
        get_observations=lambda: obs,
        reset=reset,
    )
    wrapped.step = lambda _: pytest.fail("CPU 검사에서 물리 step 금지")
    agent = handle_deprecated_rsl_rl_cfg(agent_type(), "5.5.1")
    agent.device = "cpu"
    agent.num_steps_per_env = 2
    agent.algorithm.num_learning_epochs = 1
    agent.algorithm.num_mini_batches = 1
    return env, term, wrapped, obs, agent


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("student", (False, True))
def test_configs_register_and_direct_actions_keep_old_version_separate(walking, student):
    env, _, _, _, cfg = v8_fixture(walking, student)
    env.cfg.validate()
    assert env.cfg.actions.joint_vel.class_type.__name__ == "JointVelocityAction"
    assert env.cfg.actions.joint_vel.scale == 5.0
    assert env.cfg.observations.policy.base_lin_vel is None
    assert env.cfg.observations.policy.height_scan is None
    assert env.cfg.observations.teacher.base_lin_vel is not None
    assert env.cfg.observations.teacher.wheel_contact_forces is not None
    assert not env.cfg.observations.teacher.enable_corruption
    assert env.cfg.observations.policy.history_length == (10 if student else None)
    mode, role = "Walk" if walking else "Drive", "Student" if student else "Teacher"
    assert "env_cfg_v8:" in gym.spec(f"Research-S10-Stage1V8-{mode}-{role}").kwargs["env_cfg_entry_point"]
    assert cfg.init_at_random_ep_len is False


@pytest.mark.parametrize("walking", (False, True))
def test_teacher_observes_privileged_state_student_never_reads_it(walking):
    _, _, wrapped, obs, cfg = v8_fixture(walking)
    teacher = create_training_runner(wrapped, cfg).get_inference_policy()
    changed = obs.clone()
    changed["teacher"][:, :3] += 10
    assert not torch.allclose(teacher(obs), teacher(changed))
    _, _, wrapped, obs, cfg = v8_fixture(walking, student=True)
    student = create_training_runner(wrapped, cfg).get_inference_policy()
    changed = obs.clone()
    for group in ("teacher", "critic", "velocity_target"):
        changed[group] += 100
    torch.testing.assert_close(student(obs), student(changed))
    minimal = TensorDict({"policy": obs["policy"]}, batch_size=obs.batch_size)
    torch.testing.assert_close(student(obs), student(minimal))


def test_sampler_guarantees_each_command_group_and_explores_every_task():
    sampler = TaskSampler(build_tasks(False))
    before = sampler.probabilities()
    assert torch.all(before > 0)
    torch.testing.assert_close(before.sum(), torch.tensor(1.0))
    for group in range(len(sampler.groups)):
        torch.testing.assert_close(before[sampler.group_ids == group].sum(), torch.tensor(1 / len(sampler.groups)))
    easy = 0
    sampler.update(torch.tensor([easy]), torch.tensor([0.1]), torch.tensor([True]))
    for _ in range(5):
        sampler.update(torch.tensor([easy]), torch.tensor([0.9]), torch.tensor([True]))
    assert sampler.progress[easy] > 0
    assert sampler.probabilities()[easy] > before[easy]
    restored = TaskSampler(build_tasks(False))
    restored.load_state_dict(sampler.state_dict())
    torch.testing.assert_close(restored.probabilities(), sampler.probabilities())
    with pytest.raises(ValueError, match="과제 공간"):
        TaskSampler(build_tasks(True)).load_state_dict(sampler.state_dict())


@pytest.mark.parametrize("walking", (False, True))
def test_task_commands_expose_all_directions_without_deadband_or_wrong_sign(walking):
    env, term, *_ = v8_fixture(walking, count=4096)
    ids = torch.arange(env.num_envs)
    term.assign_tasks(ids)
    term._resample_command(ids)
    direction = term.table_direction[term.task_ids]
    torch.testing.assert_close(term.motion_target.sign(), direction)
    assert set(term.sampler.groups) == {term.sampler.tasks[i].group for i in term.task_ids.tolist()}
    assert term.motion_target[:, 0].abs().max() <= term.final[0, 1]
    assert term.motion_target[:, 1].abs().max() <= term.final[1, 1]
    assert term.motion_target[:, 2].abs().max() <= term.final[2, 1]
    assert term.motion_target[direction[:, 2] != 0, 2].abs().min() >= 0.15
    torch.testing.assert_close(
        env.scene.env_origins,
        env.scene.terrain.terrain_origins[term.table_level[term.task_ids], term.table_terrain[term.task_ids]],
    )
    env.episode_length_buf.fill_(100)
    for _ in range(20):
        term._update_command()
    torch.testing.assert_close(term.command, term.motion_target)
    env.episode_length_buf.fill_(450)
    for _ in range(20):
        term._update_command()
    assert term.command.eq(0).all()


def test_turning_stationary_agent_does_not_get_task_score_or_tracking_success():
    env, term, *_ = v8_fixture()
    chosen = next(i for i, t in enumerate(term.sampler.tasks) if t.group == "left_turn" and t.terrain == 0)
    term.task_ids.fill_(chosen)
    term.vel_command_b[:] = torch.tensor([0.0, 0.0, 0.15])
    term.segment_age.fill_(2)
    env.episode_length_buf.fill_(100)
    term._update_metrics()
    assert term.task_score_sum.eq(0).all()
    assert term.task_tracking_steps.eq(0).all()
    assert term.metrics["turn_yaw_pass"].eq(0).all()


def test_fall_during_braking_reduces_task_score_despite_completed_motion():
    env, term, *_ = v8_fixture()
    chosen = next(i for i, t in enumerate(term.sampler.tasks) if t.group == "forward" and t.terrain == 0)
    term.task_ids.fill_(chosen)
    expected_steps = (term.cfg.motion_end_s - term.cfg.motion_start_s - term.cfg.ramp_time - 0.5) / env.step_dt
    for value in (term.task_score_sum, term.task_valid_steps, term.task_exposure_steps):
        value.fill_(expected_steps)
    env.episode_length_buf.fill_(450)
    env.termination_manager.terminated[0] = True
    task_curriculum(env, None)
    torch.testing.assert_close(term.sampler.score[chosen], torch.tensor(0.875))
    torch.testing.assert_close(term.sampler.survival[chosen], torch.tensor(0.75))


def passing_summary(walking=False):
    return [
        c
        | dict(
            first_reset_s=None,
            motion=dict(
                tracking_fraction=1.0,
                quiet_fraction=1.0,
                gait_contact_match=1.0,
                swing_lift_fraction_each=[1] * 4,
                contact_wheel_speed_mean=0.0,
            ),
            braking=dict(quiet_fraction=1.0),
        )
        for c in gate_cases(walking)
    ]


def write_teacher_gate(tmp_path, checkpoint, walking=False):
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(assess_gate(passing_summary(walking), digest, walking, "teacher")))
    return str(path)


def test_real_dagger_updates_student_and_estimator_but_freezes_teacher_and_resumes(tmp_path):
    _, _, teacher_env, _, teacher_cfg = v8_fixture()
    teacher_runner = create_training_runner(teacher_env, teacher_cfg)
    checkpoint = tmp_path / "teacher.pt"
    teacher_runner.save(str(checkpoint))
    _, term, wrapped, obs, cfg = v8_fixture(student=True)
    cfg.teacher_gate = write_teacher_gate(tmp_path, checkpoint)
    runner = create_training_runner(wrapped, cfg)
    runner.load(str(checkpoint), map_location="cpu")
    assert runner.alg.teacher_loaded and runner.current_learning_iteration == 0
    actor = runner.alg.get_policy()
    teacher_before = copy.deepcopy(runner.alg._raw_teacher.state_dict())
    student_before = copy.deepcopy(actor.state_dict())
    for _ in range(cfg.num_steps_per_env):
        with torch.inference_mode():
            actions = runner.alg.act(obs)
            torch.testing.assert_close(actions, actor(obs))
            torch.testing.assert_close(runner.alg.transition.privileged_actions, teacher_runner.alg.get_policy()(obs))
            runner.alg.process_env_step(obs, torch.zeros(4), torch.zeros(4), {})
    losses = runner.alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    assert losses["behavior_wheels"] > 0 and losses["velocity_mse"] > 0
    assert not torch.equal(student_before["mlp.0.weight"], actor.state_dict()["mlp.0.weight"])
    assert not torch.equal(student_before["estimator.0.weight"], actor.state_dict()["estimator.0.weight"])
    torch.testing.assert_close(teacher_before, runner.alg._raw_teacher.state_dict())
    assert all(p.grad is None for p in runner.alg._raw_teacher.parameters())
    term.sampler.update(torch.tensor([0]), torch.tensor([0.4]), torch.tensor([True]))
    student_checkpoint = tmp_path / "student.pt"
    runner.save(str(student_checkpoint))
    restored = create_training_runner(wrapped, cfg)
    restored.load(str(student_checkpoint), map_location="cpu")
    torch.testing.assert_close(restored.get_inference_policy()(obs), actor(obs))
    assert restored.alg.optimizer.state
    playback = create_playback_runner(wrapped, cfg)
    playback.load(str(student_checkpoint), map_location="cpu")
    assert not playback.alg.optimizer.state
    torch.testing.assert_close(playback.get_inference_policy()(obs), actor(obs))
    with pytest.raises(ValueError, match="추정/Oracle|역할"):
        teacher_runner.load(str(student_checkpoint))


def test_teacher_without_successful_gate_cannot_initialize_student(tmp_path):
    _, _, wrapped, _, cfg = v8_fixture()
    teacher = create_training_runner(wrapped, cfg)
    checkpoint = tmp_path / "teacher.pt"
    teacher.save(str(checkpoint))
    _, _, wrapped, _, cfg = v8_fixture(student=True)
    student = create_training_runner(wrapped, cfg)
    with pytest.raises(ValueError, match="teacher_gate"):
        student.load(str(checkpoint))


@pytest.mark.parametrize("walking", (False, True))
def test_privileged_symmetry_is_involution_and_permutates_contact_vectors(walking):
    _, _, wrapped, obs, _ = v8_fixture(walking)
    reflected, _ = augment(wrapped, obs)
    twice, _ = augment(wrapped, reflected[4:])
    torch.testing.assert_close(twice[4:], obs)
    torch.testing.assert_close(reflected["teacher"][4:, -16:-12], obs["teacher"][:, -16:-12][:, [1, 0, 3, 2]])


@pytest.mark.parametrize("walking", (False, True))
def test_gate_covers_full_envelope_and_one_failed_case_cannot_hide(walking):
    rows = passing_summary(walking)
    report = assess_gate(rows, "digest", walking, "teacher")
    assert report["passed"]
    assert max(abs(r["command"][0]) for r in rows) == (0.8 if walking else 1.5)
    assert {r["angle"] for r in rows} >= {-15, 15}
    key = (rows[0]["name"], rows[0]["terrain"], rows[0]["angle"], rows[0]["amplitude"])
    for row in rows:
        if (row["name"], row["terrain"], row["angle"], row["amplitude"]) == key:
            row["motion"]["tracking_fraction"] = 0
    assert not assess_gate(rows, "digest", walking, "teacher")["passed"]
    with pytest.raises(ValueError, match="누락"):
        assess_gate(rows[3:], "digest", walking, "teacher")


def test_gate_map_reuses_terrain_geometry_and_disables_learning():
    cfg = S10Stage1DriveV8TeacherEnvCfg()
    cases = gate_cases(False)
    configure_evaluation(cfg, cases, stage1_gate=True)
    assert cfg.scene.num_envs == len(cases)
    assert cfg.scene.terrain.terrain_generator.num_cols == 9
    assert len(terrain_columns(cases)[0]) == 9
    assert not cfg.commands.base_velocity.curriculum_enabled
    assert cfg.curriculum.forward_speed.func.__name__ == "assign_evaluation_terrain"


@pytest.mark.parametrize("student", (False, True))
def test_real_cli_resolves_v8_and_rejects_wrong_role(student, tmp_path):
    env, _, _, _, _ = v8_fixture(student=student)
    (tmp_path / "params").mkdir()
    (tmp_path / "params/env.yaml").write_text(yaml.dump(env.cfg.to_dict()))
    task = f"Research-S10-Stage1V8-Drive-{'Student' if student else 'Teacher'}"
    args, overrides = parse_args(["--task", task, "--checkpoint", str(tmp_path / "model.pt")])
    cfg, agent = prepare_configs(args, overrides)
    assert cfg.learning_role == ("student" if student else "teacher")
    assert not cfg.commands.base_velocity.curriculum_enabled
    assert agent.algorithm.symmetry_cfg is None


@pytest.mark.parametrize("walking", (False, True))
def test_student_jit_export_without_distribution_uses_only_policy_history(walking, tmp_path):
    _, _, wrapped, obs, cfg = v8_fixture(walking, student=True)
    runner = create_training_runner(wrapped, cfg)
    actor = runner.get_inference_policy()
    assert actor.distribution is None and actor.output_std.eq(0).all()
    with torch.inference_mode():
        torch.testing.assert_close(actor.as_onnx()(obs["policy"]), actor(obs))
    runner.export_policy_to_jit(str(tmp_path))
    exported = torch.jit.load(str(tmp_path / "policy.pt"))
    with torch.inference_mode():
        torch.testing.assert_close(exported(obs["policy"]), actor(obs))


def test_student_cli_preflight_and_gate_checkpoint_hash_fail_before_launch(tmp_path):
    with pytest.raises(ValueError, match="로컬"):
        preflight_student_training(["--task", "Research-S10-Stage1V8-Drive-Student"])
    _, _, wrapped, _, cfg = v8_fixture()
    path = tmp_path / "teacher.pt"
    create_training_runner(wrapped, cfg).save(str(path))
    gate = write_teacher_gate(tmp_path, path)
    argv = ["--task", "Research-S10-Stage1V8-Drive-Student", "--checkpoint", str(path), f"agent.teacher_gate={gate}"]
    preflight_student_training(argv)
    saved = json.loads((tmp_path / "gate.json").read_text())
    saved["checkpoint_sha256"] = "wrong"
    (tmp_path / "gate.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="같은 체크포인트"):
        preflight_student_training(argv)


def test_sampler_rejects_changed_bin_meaning_even_when_number_of_tasks_matches():
    _, term, *_ = v8_fixture()
    state = term.sampler.state_dict()
    env, _, *_ = v8_fixture()
    env.cfg.commands.base_velocity.bin_edges = (0.0, 0.1, 0.5, 1.0)
    changed = TaskVelocityCommand(env.cfg.commands.base_velocity, env)
    with pytest.raises(ValueError, match="과제 공간"):
        changed.sampler.load_state_dict(state)


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("student", (False, True))
def test_native_training_launcher_validates_v8_without_launching(walking, student):
    import argparse

    from isaaclab.app import add_launcher_args
    from isaaclab.app.sim_launcher import validate_launch

    from isaaclab_tasks.utils import resolve_task_config

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args(["--viz", "none"])
    task = f"Research-S10-Stage1V8-{'Walk' if walking else 'Drive'}-{'Student' if student else 'Teacher'}"
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=())
    scan, kit_sources = validate_launch(cfg, args)
    assert not kit_sources and not scan.has_ovphysx_physics and not scan.has_kit_physics


def test_slope_root_reset_adds_clearance_without_changing_flat_pose():
    from s10_locomotion.tasks.locomotion.config.s10.stage1.events import TerrainSafeRootReset
    from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import PlanarSlopeCfg

    env, *_ = v8_fixture()
    # 과거 경사판 reset은 보존하지만 현재 피라미드 학습에서는 사용하지 않습니다.
    terrains = env.cfg.scene.terrain.terrain_generator.sub_terrains
    terrains["slope"] = PlanarSlopeCfg(maximum_angle_degrees=15.0)
    terrains["slope_inv"] = PlanarSlopeCfg(maximum_angle_degrees=-15.0)
    asset = env.scene["robot"]
    asset.device = "cpu"
    asset.data.default_root_pose = SimpleNamespace(torch=torch.tensor([0, 0, 0.43, 0, 0, 0, 1.0]).repeat(4, 1))
    asset.data.default_root_vel = SimpleNamespace(torch=torch.zeros(4, 6))
    recorded = {}
    asset.write_root_pose_to_sim_index = lambda root_pose, env_ids: recorded.update(pose=root_pose)
    asset.write_root_velocity_to_sim_index = lambda root_velocity, env_ids: recorded.update(velocity=root_velocity)
    env.scene.env_origins.zero_()
    env.scene.terrain.terrain_types[:] = torch.arange(4)
    env.scene.terrain.terrain_levels.fill_(9)
    reset = TerrainSafeRootReset(env.cfg.events.randomize_reset_base, env)
    reset(env, torch.arange(4), {"x": (0.25, 0.25)}, {})
    torch.testing.assert_close(recorded["pose"][:2, 2], torch.full((2,), 0.43))
    assert recorded["pose"][2:, 2].gt(0.60).all()
    assert recorded["pose"][2:, 2].lt(0.65).all()
    torch.testing.assert_close(recorded["velocity"], torch.zeros(4, 6))


@pytest.mark.parametrize("inverted", (False, True))
def test_pyramid_slopes_cover_tile_without_holes_and_have_long_ramps(inverted):
    from isaaclab.terrains import HfPyramidSlopedTerrainCfg

    cfg = S10Stage1DriveV8TeacherEnvCfg()
    generator = cfg.scene.terrain.terrain_generator
    terrain = copy.deepcopy(generator.sub_terrains["slope_inv" if inverted else "slope"])
    assert isinstance(terrain, HfPyramidSlopedTerrainCfg)
    assert terrain.inverted is inverted
    terrain.size = generator.size
    terrain.horizontal_scale = generator.horizontal_scale
    terrain.vertical_scale = generator.vertical_scale
    terrain.slope_threshold = generator.slope_threshold
    meshes, origin = terrain.function(1.0, terrain)
    vertices = meshes[0].vertices
    # 네 변의 높이가 모두 0이라 이웃 평지와 연결됩니다.
    boundary = np.isclose(vertices[:, 0], 0) | np.isclose(vertices[:, 0], terrain.size[0])
    boundary |= np.isclose(vertices[:, 1], 0) | np.isclose(vertices[:, 1], terrain.size[1])
    np.testing.assert_allclose(vertices[boundary, 2], 0)
    triangles = vertices[meshes[0].faces, :2]
    ab, ac = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    covered_area = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum() / 2
    assert covered_area == pytest.approx(24 * 24)
    centerline = np.isclose(vertices[:, 1], origin[1]) & (vertices[:, 0] < origin[0])
    ramp = centerline & (np.abs(vertices[:, 2]) > 0.001) & (np.abs(vertices[:, 2] - origin[2]) > 0.001)
    assert np.ptp(vertices[ramp, 0]) > 8.0
    center = (np.abs(vertices[:, :2] - origin[:2]) <= 0.65).all(axis=1)
    np.testing.assert_allclose(vertices[center, 2], origin[2])
    assert bool(origin[2] < 0) is inverted
    assert cfg.events.randomize_reset_base.func.__name__ == "reset_root_state_uniform"
    assert "wheel_extent" not in cfg.events.randomize_reset_base.params


def test_v8_compact_playback_uses_longer_pyramid_tiles_without_changing_training():
    from s10_locomotion.playback_terrain import configure_compact_terrain

    cfg = S10Stage1DriveV8TeacherEnvCfg()
    configure_compact_terrain(cfg)
    assert cfg.scene.terrain.terrain_generator.size == (12.0, 12.0)
    assert S10Stage1DriveV8TeacherEnvCfg().scene.terrain.terrain_generator.size == (24.0, 24.0)
    assert cfg.scene.terrain.terrain_generator.sub_terrains["slope"].platform_width == 2.0


def test_curriculum_rejects_previous_slab_statistics_and_changed_pyramid_geometry():
    from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import PlanarSlopeCfg

    env, term, *_ = v8_fixture()
    state = term.sampler.state_dict()
    sub_terrains = env.cfg.scene.terrain.terrain_generator.sub_terrains
    sub_terrains["slope"].platform_width = 3.0
    changed = TaskVelocityCommand(env.cfg.commands.base_velocity, env)
    with pytest.raises(ValueError, match="과제 공간"):
        changed.sampler.load_state_dict(state)
    sub_terrains["slope"] = PlanarSlopeCfg(maximum_angle_degrees=15.0)
    previous = TaskVelocityCommand(env.cfg.commands.base_velocity, env)
    with pytest.raises(ValueError, match="과제 공간"):
        term.sampler.load_state_dict(previous.sampler.state_dict())


def test_checkpoint_from_before_module_relocation_keeps_curriculum_and_policy(tmp_path, monkeypatch):
    # 이전 배치에서 실제로 직렬화되던 클래스 경로로 체크포인트를 만듭니다.
    with monkeypatch.context() as legacy:
        legacy.setattr(
            TaskVelocityCommand, "__module__", "s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum_v8"
        )
        _, old_term, wrapped, obs, cfg = v8_fixture()
        old_term.sampler.update(torch.tensor([0]), torch.tensor([0.6]), torch.tensor([True]))
        runner = create_training_runner(wrapped, cfg)
        checkpoint = tmp_path / "before_layout_change.pt"
        runner.save(str(checkpoint))
        with torch.inference_mode():
            expected = runner.get_inference_policy()(obs)
        previous_state = old_term.sampler.state_dict()
    _, term, wrapped, _, cfg = v8_fixture()
    assert previous_state["signature"] != term.sampler.signature
    restored = create_training_runner(wrapped, cfg)
    restored.load(str(checkpoint), map_location="cpu")
    with torch.inference_mode():
        torch.testing.assert_close(restored.get_inference_policy()(obs), expected)
    for field in ("count", "score", "progress", "survival"):
        torch.testing.assert_close(term.sampler.state_dict()[field], previous_state[field])
