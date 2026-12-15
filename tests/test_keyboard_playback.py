"""키 입력·명령 manager 연결·재생 설정을 시뮬레이션 없이 검사합니다."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from s10_locomotion.playback import (
    KeyboardVelocityCommand,
    Stage1KeyboardVelocityCommand,
    keyboard_velocity,
    parse_args,
    prepare_configs,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import Stage1VelocityCommand
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg import S10Stage1DriveEnvCfg
from s10_locomotion.tasks.locomotion.mdp.commands import UniformThresholdVelocityCommandCfg


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (set(), (0.0, 0.0, 0.0)),
        ({"i", "j", "u"}, (0.5, 0.25, 0.75)),
        ({"k", "l", "o"}, (-0.5, -0.25, -0.75)),
        ({"shift", "i", "l", "o"}, (1.0, -0.4, -1.0)),
        ({"i", "k", "j", "l", "u", "o"}, (0.0, 0.0, 0.0)),
        ({"x", "shift", "i", "j", "u"}, (0.0, 0.0, 0.0)),
        ({"w", "a", "s", "d"}, (0.0, 0.0, 0.0)),
    ],
)
def test_held_keys_release_stop_and_camera_keys(keys, expected):
    assert keyboard_velocity(keys.__contains__) == expected


@pytest.mark.parametrize("training_noise", (False, True))
def test_only_playback_config_changes(training_noise):
    argv = ["--checkpoint", "/unused/model.pt", "--training_map"] + (["--train_env_cfg"] if training_noise else [])
    args, overrides = parse_args(argv)
    cfg, agent = prepare_configs(args, overrides)
    cfg.validate()
    original = S10Stage1DriveEnvCfg()
    assert cfg.commands.base_velocity.class_type is Stage1KeyboardVelocityCommand
    assert cfg.commands.base_velocity.heading_command is False
    assert cfg.commands.base_velocity.ranges.heading is None
    assert cfg.scene.num_envs == 1
    assert cfg.seed == agent.seed
    assert cfg.observations.policy.enable_corruption == training_noise
    assert cfg.terminations.time_out is None
    assert cfg.terminations.bad_orientation_2.func is original.terminations.bad_orientation_2.func
    assert cfg.terminations.terrain_out_of_bounds is not None
    assert cfg.events.randomize_push_robot is None
    assert original.events.randomize_push_robot is not None
    assert cfg.events.randomize_reset_base.params == original.events.randomize_reset_base.params
    assert cfg.actions.to_dict() == original.actions.to_dict()
    assert cfg.rewards.to_dict() == original.rewards.to_dict()
    assert cfg.scene.robot.actuators == original.scene.robot.actuators
    assert cfg.scene.terrain.terrain_generator.to_dict() == original.scene.terrain.terrain_generator.to_dict()
    assert original.commands.base_velocity.class_type is Stage1VelocityCommand
    assert original.commands.base_velocity.heading_command is False
    assert original.terminations.time_out is not None
    assert original.scene.num_envs == 4096


def test_actual_command_reset_and_compute_never_restore_random_commands():
    command_cfg = UniformThresholdVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 6.0),
        heading_command=False,
        debug_vis=False,
        ranges=UniformThresholdVelocityCommandCfg.Ranges(lin_vel_x=(-1, 1), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-1, 1)),
    )
    keys = {"u"}
    robot = SimpleNamespace(
        find_joints=lambda _: ([0, 1, 2, 3], ["knee"] * 4),
        data=SimpleNamespace(
            root_lin_vel_b=SimpleNamespace(torch=torch.zeros(1, 3)),
            root_ang_vel_b=SimpleNamespace(torch=torch.zeros(1, 3)),
            root_pos_w=SimpleNamespace(torch=torch.zeros(1, 3)),
            joint_pos=SimpleNamespace(torch=torch.zeros(1, 4)),
            default_joint_pos=SimpleNamespace(torch=torch.zeros(1, 4)),
        ),
    )
    viewer = SimpleNamespace(cfg=SimpleNamespace(visualizer_type="newton_gl"), is_key_down=keys.__contains__)
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.02,
        scene={"robot": robot},
        sim=SimpleNamespace(
            visualizers=[viewer], vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda _: None)
        ),
    )
    command = KeyboardVelocityCommand(command_cfg, env)
    command.reset()
    torch.testing.assert_close(command.command, torch.tensor([[0.0, 0.0, 0.75]]))
    assert set(command.metrics) >= {"base_z", "knee_pos", "error_vel_xy", "error_vel_yaw"}
    keys.clear()
    command.compute(0.02)
    assert torch.count_nonzero(command.command) == 0
    keys.update({"shift", "k", "o"})
    command.time_left.zero_()  # 주기적 자동 샘플링 때도 키 입력을 유지해야 합니다.
    command.compute(0.02)
    torch.testing.assert_close(command.command, torch.tensor([[-1.0, 0.0, -1.0]]))
    command.reset(slice(None))
    torch.testing.assert_close(command.command, torch.tensor([[-1.0, 0.0, -1.0]]))


def test_cli_defaults_and_rejects_unusable_keyboard_settings():
    args, overrides = parse_args(["--checkpoint", "/unused/model.pt", "physics=newton_mjwarp"])
    assert args.visualizer == ["newton_gl"]
    assert args.real_time
    assert not args.training_map
    assert args.speed_ui
    legacy, _ = parse_args(["--checkpoint", "/unused/model.pt", "--no-speed-ui"])
    assert not legacy.speed_ui
    assert overrides == ["physics=newton_mjwarp"]
    for extra in (["--viz", "none"], ["--num_envs", "2"], ["--unknown", "value"]):
        with pytest.raises(SystemExit):
            parse_args(["--checkpoint", "/unused/model.pt", *extra])


@pytest.mark.parametrize("mode", ("Drive", "Walk"))
def test_compact_map_is_play_only_and_training_map_remains_available(mode):
    from isaaclab.utils.string import callable_to_string

    from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg import (
        S10Stage1DriveEnvCfg,
        S10Stage1WalkEnvCfg,
    )

    cls = S10Stage1DriveEnvCfg if mode == "Drive" else S10Stage1WalkEnvCfg
    original = cls()
    saved = original.scene.terrain.to_dict()
    argv = ["--checkpoint", "/unused/model.pt", "--task", f"Research-S10-Stage1-{mode}"]
    args, overrides = parse_args(argv)
    compact, _ = prepare_configs(args, overrides)
    generator = compact.scene.terrain.terrain_generator
    assert generator.size == (4.0, 4.0)
    assert (generator.num_rows, generator.num_cols) == (2, 4)
    assert list(generator.sub_terrains) == ["flat", "low_rough", "slope", "slope_inv"]
    for name, sub in generator.sub_terrains.items():
        reference = original.scene.terrain.terrain_generator.sub_terrains[name].function
        actual_function = callable_to_string(sub.function) if callable(sub.function) else sub.function
        expected_function = callable_to_string(reference) if callable(reference) else reference
        assert actual_function == expected_function
        assert sub.proportion == 0.25
    assert compact.scene.terrain.max_init_terrain_level == 0
    assert compact.terminations.terrain_out_of_bounds.params["distance_buffer"] == 0.5
    assert compact.rewards.to_dict() == original.rewards.to_dict()
    assert compact.actions.to_dict() == original.actions.to_dict()
    assert compact.scene.robot.to_dict() == original.scene.robot.to_dict()
    args, overrides = parse_args([*argv, "--training_map"])
    full, _ = prepare_configs(args, overrides)
    assert full.scene.terrain.to_dict() == saved
    assert full.terminations.terrain_out_of_bounds.params == original.terminations.terrain_out_of_bounds.params
    assert cls().scene.terrain.to_dict() == saved


def test_compact_map_generates_all_four_terrain_types_at_two_difficulties():
    from isaaclab.terrains import TerrainGenerator

    from s10_locomotion.playback_terrain import configure_compact_terrain
    from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg import S10Stage1DriveEnvCfg

    cfg = S10Stage1DriveEnvCfg()
    configure_compact_terrain(cfg)
    generator_cfg = cfg.scene.terrain.terrain_generator
    generator_cfg.seed = 42
    calls = []
    for name, sub in generator_cfg.sub_terrains.items():
        original_function = sub.function

        def capture(difficulty, sub_cfg, *, kind=name, function=original_function):
            calls.append((kind, difficulty))
            return function(difficulty, sub_cfg)

        sub.function = capture
    # CPU에서 지형 메시만 생성합니다. 물리 환경·렌더러·정책은 만들지 않습니다.
    terrain = TerrainGenerator(generator_cfg, device="cpu")
    assert terrain.terrain_origins.shape == (2, 4, 3)
    for name in generator_cfg.sub_terrains:
        difficulties = sorted(value for kind, value in calls if kind == name)
        assert len(difficulties) == 2
        assert 0 <= difficulties[0] < 0.5 <= difficulties[1] < 1.0


def test_script_defaults_to_keyboard_and_preserves_explicit_auto_play(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/play.py"
    spec = importlib.util.spec_from_file_location("s10_play_script", path)
    play = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(play)
    calls = []
    monkeypatch.setattr("s10_locomotion.playback.main", lambda argv: calls.append(argv))
    monkeypatch.setattr(sys, "argv", [str(path), "--keyboard", "--checkpoint", "/model.pt"])
    play.main()
    assert calls == [["--checkpoint", "/model.pt"]]

    import isaaclab.cli

    monkeypatch.setattr(isaaclab.cli, "play", lambda: calls.append("official"))
    monkeypatch.setattr(sys, "argv", [str(path), "--checkpoint", "/model.pt"])
    play.main()
    assert calls[-1] == ["--checkpoint", "/model.pt"]
    monkeypatch.setattr(sys, "argv", [str(path), "--auto", "--checkpoint", "/model.pt"])
    play.main()
    assert calls[-1] == "official"
    assert "--auto" not in sys.argv
