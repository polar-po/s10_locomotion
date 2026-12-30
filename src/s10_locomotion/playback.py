"""학습 설정과 분리된 S10 키보드 명령 및 RSL-RL 정책 재생입니다."""

import argparse
from collections.abc import Callable
from pathlib import Path

from isaaclab.utils import replace

from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.playback_ui import sensor_keyboard_ranges
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import Stage1VelocityCommand
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import (
    KinematicVelocityCommand,
    SensorVelocityCommand,
    UnifiedVelocityCommand,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import SensorControlCommand
from s10_locomotion.tasks.locomotion.config.s10.stage2.commands import UnifiedControl
from s10_locomotion.tasks.locomotion.mdp.commands import UniformThresholdVelocityCommand

CONTROLS = """시각화 창을 클릭하고 영문 입력 상태에서 조작하세요.
I / K: 전진 / 후진       J / L: 왼쪽 / 오른쪽 이동
U / O: 왼쪽 / 오른쪽 회전
키를 놓으면 정지 명령. X는 다른 이동 키보다 우선하는 정지 명령입니다.
여러 키를 함께 누를 수 있습니다. 명령은 몸통 기준입니다.
기본 속도: 전후 0.5 m/s, 좌우 0.25 m/s, 회전 0.75 rad/s
왼쪽 Shift와 함께: 전후 1.0 m/s, 좌우 0.4 m/s, 회전 1.0 rad/s
WASD: 기존 카메라 이동. Space: 시뮬레이션 일시정지 / 재개.
종료: Esc 또는 터미널 Ctrl+C. 에피소드 재시작은 뷰어의 Reset Episode를 사용하세요.
"""


def keyboard_velocity(is_down: Callable[[str], bool]) -> tuple[float, float, float]:
    """Go2와 같은 키 배치로 몸통 기준 (vx, vy, yaw rate)를 만듭니다."""
    if is_down("x"):
        return (0.0, 0.0, 0.0)
    speeds = (1.0, 0.4, 1.0) if is_down("shift") else (0.5, 0.25, 0.75)
    return tuple(
        speed * (int(is_down(positive)) - int(is_down(negative)))
        for speed, (positive, negative) in zip(speeds, (("i", "k"), ("j", "l"), ("u", "o")), strict=True)
    )


class KeyboardVelocityCommand(UniformThresholdVelocityCommand):
    """Deep의 명령 인터페이스·추가 지표를 유지하고 자동 샘플링을 대체합니다."""

    def __init__(self, cfg, env):
        self._last_target = None
        super().__init__(cfg, env)

    def _resample_command(self, env_ids):
        # 초기 reset과 주기적 재샘플링에서도 임의 명령을 넣지 않습니다.
        self._update_command()

    def _update_command(self):
        viewer = next((viz for viz in self._env.sim.visualizers if viz.cfg.visualizer_type == "newton_gl"), None)
        if viewer is None:
            raise RuntimeError("키보드 재생에는 --viz newton_gl이 필요합니다.")
        target = keyboard_velocity(viewer.is_key_down)
        for axis, value in enumerate(target):
            self.vel_command_b[:, axis] = value
        self.is_heading_env.zero_()
        self.is_standing_env.fill_(target == (0.0, 0.0, 0.0))
        if target != self._last_target:
            print(f"속도 명령: vx={target[0]:+.2f} m/s, vy={target[1]:+.2f} m/s, yaw={target[2]:+.2f} rad/s")
            self._last_target = target


def stage1_keyboard_velocity(is_down, cfg, learned_limits=None):
    """일반 키는 초기 상한, Shift는 제공된 학습 상한 또는 명시적인 최종 상한입니다."""
    if is_down("x"):
        return (0.0, 0.0, 0.0)
    bounds = (
        (cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y, cfg.ranges.ang_vel_z) if is_down("shift") else (cfg.initial_ranges)
    )
    if is_down("shift") and learned_limits is not None:
        bounds = learned_limits
    result = []
    for (low, high), (positive, negative) in zip(bounds, (("i", "k"), ("j", "l"), ("u", "o")), strict=True):
        direction = int(is_down(positive)) - int(is_down(negative))
        result.append(high if direction > 0 else low if direction < 0 else 0.0)
    # 대각 입력에서도 병진 속도 크기가 전진 상한을 넘지 않도록 합니다.
    norm = (result[0] ** 2 + result[1] ** 2) ** 0.5
    scale = min(1.0, bounds[0][1] / max(norm, 1e-6))
    return (result[0] * scale, result[1] * scale, result[2])


def capability_keyboard_limits(term, target):
    """전체 평균 대신 해당 명령 종류에서 샘플링하던 상한을 사용합니다."""
    x, y, yaw = target
    groups = []
    if x:
        name = "forward" if x > 0 else "backward"
        groups.append(name + ("_left" if yaw > 0 else "_right") if yaw else name)
    elif yaw:
        groups.append("left_turn" if yaw > 0 else "right_turn")
    if y:
        groups.append("left_side" if y > 0 else "right_side")
    if not groups:
        groups = ["stop"]
    stage = min(term.keyboard_speed_stages.get(group, 0) for group in groups)
    fraction = stage / term.cfg.capability["stages"]
    return (term.initial + fraction * (term.final - term.initial)).tolist()


class _Stage1KeyboardMixin:
    """보행 위상과 지표는 유지하면서 명령만 직접 키 입력으로 대체합니다."""

    def __init__(self, cfg, env):
        self._last_target = None
        super().__init__(cfg, env)
        self.progress = cfg.initial_progress

    def _resample_command(self, env_ids):
        self._last_target = None
        self._update_command()

    def _update_command(self):
        viewer = next((viz for viz in self._env.sim.visualizers if viz.cfg.visualizer_type == "newton_gl"), None)
        if viewer is None:
            raise RuntimeError("키보드 재생에는 --viz newton_gl이 필요합니다.")
        panel = getattr(self, "speed_panel", None)
        if panel is None:
            learned = self.limits.tolist() if self.cfg.improved_control and not self.cfg.keyboard_untrained else None
            if hasattr(self, "keyboard_speed_stages") and not self.cfg.keyboard_untrained:
                requested = stage1_keyboard_velocity(viewer.is_key_down, self.cfg)
                learned = capability_keyboard_limits(self, requested)
            target = stage1_keyboard_velocity(viewer.is_key_down, self.cfg, learned)
        else:
            target = panel.target(self)
            self.cfg.keyboard_raw = panel.raw_commands
        if target != self._last_target:
            self.segment_age.zero_()
            if self.cfg.improved_control:
                self.ramp_start.copy_(self.vel_command_b)
                self.target[:] = self.target.new_tensor(target)
                self.ramp_age.zero_()
                duration = self.cfg.ramp_time + (0.10 - self.cfg.ramp_time) * self.transition_progress
                self.ramp_duration.fill_(0.0 if self.cfg.keyboard_raw else duration)
        else:
            self.segment_age += self._env.step_dt
        if self.cfg.improved_control:
            self.ramp_age += self._env.step_dt
            alpha = (self.ramp_age / self.ramp_duration.clamp_min(1e-6)).clamp(max=1)
            self.vel_command_b[:] = self.ramp_start.lerp(self.target, alpha[:, None])
        else:
            for axis, value in enumerate(target):
                self.vel_command_b[:, axis] = value
        self._advance_gait()
        if target != self._last_target:
            print(f"속도 명령: vx={target[0]:+.2f} m/s, vy={target[1]:+.2f} m/s, yaw={target[2]:+.2f} rad/s")
            self._last_target = target


class Stage1KeyboardVelocityCommand(_Stage1KeyboardMixin, Stage1VelocityCommand):
    """수정된 1단계 정책의 키보드 명령입니다."""


class SensorKeyboardVelocityCommand(_Stage1KeyboardMixin, SensorVelocityCommand):
    """v14 학습의 주파수 관측·착지 후 정지 동작을 유지합니다."""

    def assign_tasks(self, ids):
        # 키보드 재생에서는 명령과 지형을 자동 샘플링하지 않습니다.
        pass


class KinematicKeyboardVelocityCommand(_Stage1KeyboardMixin, KinematicVelocityCommand):
    """v15 학습의 가변 clock/관측 계약을 유지하는 키보드 명령입니다."""

    def assign_tasks(self, ids):
        # 키보드 재생은 명령/지형을 자동 샘플링하지 않습니다.
        pass


class UnifiedKeyboardVelocityCommand(_Stage1KeyboardMixin, UnifiedVelocityCommand):
    def assign_tasks(self, ids):
        pass


class SensorControlKeyboardCommand(SensorControlCommand):
    """Keyboard commands use the same clock, state machine, and references as training."""

    def set_command(self, value):
        panel = getattr(self, "speed_panel", None)
        if panel is None or not panel.extended:
            return super().set_command(value)
        bounds = self.requested.new_tensor(panel.bounds)
        # The extended Play panel requests the actual policy command. Keep the
        # training sampler and scripted evaluation on their own feasibility path.
        self.requested.copy_(self.requested.new_tensor(value).clamp(bounds[:, 0], bounds[:, 1]))

    def _resample_command(self, env_ids):
        self.requested[env_ids] = 0

    def _update_command(self):
        viewer = next((v for v in self._env.sim.visualizers if v.cfg.visualizer_type == "newton_gl"), None)
        if viewer is None:
            raise RuntimeError("키보드 재생에는 --viz newton_gl이 필요합니다.")
        panel = getattr(self, "speed_panel", None)
        if isinstance(self, UnifiedKeyboardCommand):
            self._read_mode(viewer, panel)
        if panel is not None:
            self.set_command(panel.target(self))
        else:
            from types import SimpleNamespace

            limits = sensor_keyboard_ranges(self)
            keyboard = SimpleNamespace(ranges=self.cfg.ranges, initial_ranges=limits)
            shift = limits if isinstance(self, UnifiedKeyboardCommand) else None
            self.set_command(stage1_keyboard_velocity(viewer.is_key_down, keyboard, shift))
        super()._update_command()


class UnifiedKeyboardCommand(SensorControlKeyboardCommand, UnifiedControl):
    """Keep mode intent on the host until the next command update, including during stops."""

    keyboard_walk = False
    _mode_key_down = False

    def _read_mode(self, viewer, panel):
        down = viewer.is_key_down("m")
        if down and not self._mode_key_down:
            if panel is None:
                self.keyboard_walk = not self.keyboard_walk
                print("요청 모드 " + ("Walk" if self.keyboard_walk else "Drive"))
            elif not panel.block_keyboard:
                panel.select_mode(not self.keyboard_walk)
        self._mode_key_down = down
        self.extended_play = panel is not None and panel.extended
        self.set_walk_mode(self.keyboard_walk)


def configure_keyboard(env_cfg):
    """이 재생 인스턴스의 명령 소스를 바꾸고 시간 제한 자동 종료를 해제합니다."""
    command = env_cfg.commands.base_velocity
    if getattr(env_cfg, "stage1_revision", None) in (17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
        env_cfg.validate_control_contract()
        keyboard_type = (
            UnifiedKeyboardCommand
            if getattr(env_cfg, "stage2_revision", None) in (1, 3)
            else SensorControlKeyboardCommand
        )
        env_cfg.commands.base_velocity = replace(command, class_type=keyboard_type)
        env_cfg.curriculum.terrain_levels = None
        env_cfg.terminations.time_out = None
        return
    stage1 = issubclass(command.class_type, Stage1VelocityCommand)
    keyboard_type = Stage1KeyboardVelocityCommand if stage1 else KeyboardVelocityCommand
    if getattr(env_cfg, "stage1_revision", None) == 16:
        keyboard_type = UnifiedKeyboardVelocityCommand
    elif getattr(env_cfg, "stage1_revision", None) == 15:
        keyboard_type = KinematicKeyboardVelocityCommand
    elif getattr(env_cfg, "stage1_revision", None) == 14:
        keyboard_type = SensorKeyboardVelocityCommand
    env_cfg.commands.base_velocity = replace(
        command,
        class_type=keyboard_type,
        ranges=replace(command.ranges, heading=None),
        heading_command=False,
        rel_heading_envs=0.0,
        rel_standing_envs=0.0,
        debug_vis=False,
    )
    # 사용자 명령을 자동 커리큘럼으로 변경하지 않습니다.
    env_cfg.curriculum.command_levels = None
    if stage1:
        env_cfg.commands.base_velocity.curriculum_enabled = False
        env_cfg.curriculum.forward_speed = None
    env_cfg.terminations.time_out = None


def parse_args(argv=None):
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description="저장된 S10 정책을 IJKL/UO 키로 직접 조작합니다.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="재생할 로컬 체크포인트 경로")
    parser.add_argument("--task", default="Research-S10-Stage1-Drive")
    parser.add_argument("--rl_library", choices=("rsl_rl",), default="rsl_rl")
    parser.add_argument("--num_envs", type=int, choices=(1,), default=1, help="키보드 재생은 로봇 1대로 실행합니다.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train_env_cfg", action="store_true", help="학습 때의 관측 노이즈를 포함합니다.")
    parser.add_argument("--training_map", action="store_true", help="작은 재생 지도 대신 원래 학습 지도를 사용합니다.")
    parser.add_argument("--fast", action="store_true", help="실시간 속도 제한을 해제합니다.")
    parser.add_argument("--no_control_plots", action="store_true", help="S10 제어 계측 Live Plots를 끕니다.")
    parser.add_argument("--telemetry-output", type=Path, help="제어 기록을 저장할 새 폴더 (생략하면 저장하지 않음)")
    speed_ui = parser.add_mutually_exclusive_group()
    speed_ui.add_argument("--speed-ui", dest="speed_ui", action="store_true", help="키별 속도 UI (기본)")
    speed_ui.add_argument("--no-speed-ui", dest="speed_ui", action="store_false", help="기존 Shift 키보드 방식")
    parser.set_defaults(speed_ui=True)
    parser.add_argument("--raw_commands", action="store_true", help="v5 키보드 명령을 완충 없이 즉시 바꿉니다.")
    parser.add_argument(
        "--untrained_limits", action="store_true", help="v5 Shift에서 학습 도달 상한 대신 최종 목표 상한을 사용합니다."
    )
    parser.add_argument(
        "--training_disturbances", action="store_true", help="재생 중에도 학습 설정의 주기적 밀침을 적용합니다."
    )
    add_launcher_args(parser)
    args, overrides = parser.parse_known_args(argv)
    if args.telemetry_output is not None and args.telemetry_output.expanduser().exists():
        parser.error("기존 기록을 보존하기 위해 새 --telemetry-output 경로가 필요합니다.")
    if any("=" not in token or token.startswith("--") for token in overrides):
        parser.error(f"알 수 없는 인자: {' '.join(overrides)}")
    if args.visualizer is None:
        args.visualizer = ["newton_gl"]
    if args.visualizer != ["newton_gl"]:
        parser.error("키보드 재생은 --viz newton_gl만 지원합니다.")
    args.real_time = not args.fast
    args.video = False
    args.video_length = None
    return args, overrides


def prepare_configs(args, overrides=()):
    from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

    from isaaclab_tasks.utils import resolve_task_config

    import s10_locomotion.tasks  # noqa: F401

    env_cfg, agent_cfg = resolve_task_config(
        args.task, "rsl_rl_cfg_entry_point", play_mode=not args.train_env_cfg, overrides=overrides
    )
    validate_checkpoint_revision(args.checkpoint, env_cfg)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = args.num_envs
    if args.seed is not None:
        agent_cfg.seed = args.seed
    env_cfg.seed = agent_cfg.seed
    configure_keyboard(env_cfg)
    if not args.training_disturbances:
        env_cfg.events.randomize_push_robot = None
    command = env_cfg.commands.base_velocity
    if issubclass(command.class_type, Stage1VelocityCommand):
        command.keyboard_raw = args.raw_commands
        command.keyboard_untrained = args.untrained_limits
    # 추론에서는 학습용 증강을 만들 필요가 없습니다.
    agent_cfg.algorithm.symmetry_cfg = None
    if (
        issubclass(env_cfg.commands.base_velocity.class_type, (Stage1VelocityCommand, SensorControlCommand))
        and not args.training_map
    ):
        configure_compact_terrain(env_cfg)
    return env_cfg, agent_cfg


def validate_checkpoint_revision(checkpoint, env_cfg):
    """관측·물리·보상 설정 버전이 다른 체크포인트를 섞어 재생하지 않습니다."""
    import yaml

    revision = getattr(env_cfg, "stage1_revision", None)
    if revision in (17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
        import torch

        from s10_locomotion.baseline_runner import prepare_playback_contract

        saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
        infos = saved.get("infos") or {}
        prepare_playback_contract(env_cfg, infos.get("s10_control_contract"))
        return infos
    params = Path(checkpoint).expanduser().resolve().parent / "params" / "env.yaml"
    if revision in (6, 7, 8, 9, 10, 101, 11, 12, 13, 14, 15, 16) and not params.is_file():
        raise ValueError(f"v{revision} 행동 의미를 확인하려면 체크포인트의 params/env.yaml이 필요합니다.")
    if revision is None or not params.is_file():
        return
    # BaseLoader는 python tuple 등 저장 태그를 실행하지 않고 문자열로만 읽습니다.
    saved = yaml.load(params.read_text(), Loader=yaml.BaseLoader)
    saved_revision = int(saved.get("stage1_revision", 1))
    previous = 3 if env_cfg.commands.base_velocity.walking else 2
    if revision == 5 and saved_revision in (previous, 4):
        # 성공한 기존 정책의 관측·행동·물리는 유지하고 원래 고정 출발 위상을 사용합니다.
        env_cfg.commands.base_velocity.advanced_curriculum = saved_revision == 4
        env_cfg.commands.base_velocity.improved_control = False
        env_cfg.rewards.mirror_posture.params["turning_weight"] = 0.0
        env_cfg.stage1_revision = saved_revision
        generator = saved.get("scene", {}).get("terrain", {}).get("terrain_generator", {})
        if "size" in generator:
            env_cfg.scene.terrain.terrain_generator.size = tuple(float(x) for x in generator["size"])
        print(f"기존 v{saved_revision} 정책 재생: 저장 당시 보행 위상 유지. v5 보상으로 학습된 정책이 아닙니다.")
        return
    if saved_revision != revision:
        guidance = (
            "v2/v3·v4·v5는 기존 Task, v6는 Stage1V6, v7은 Stage1V7, "
            "v8~v13은 같은 버전·교사/학생 역할, v14는 같은 버전의 직접 PPO Task에서 재생하세요."
        )
        raise ValueError(f"체크포인트는 1단계 v{saved_revision}, task는 v{revision}입니다. " + guidance)
    if revision in (7, 8, 9, 10, 101, 11, 12, 13, 14, 15, 16):
        if (
            saved.get("velocity_source") != env_cfg.velocity_source
            or int(saved.get("velocity_history_length", -1)) != env_cfg.velocity_history_length
        ):
            raise ValueError("추정/Oracle 종류 또는 히스토리 길이가 다른 체크포인트입니다.")
        walking = saved.get("commands", {}).get("base_velocity", {}).get("walking")
        if str(walking).lower() != str(env_cfg.commands.base_velocity.walking).lower():
            raise ValueError("주행/보행 체크포인트의 task가 다릅니다.")
        if revision in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16) and saved.get("learning_role") != env_cfg.learning_role:
            raise ValueError("교사/학생 체크포인트의 역할이 다릅니다.")


def frame_robot(env):
    """시작할 때만 로봇을 가까이 비춥니다. 이후 카메라는 사용자가 조작합니다."""
    position = env.scene["robot"].data.root_pos_w.torch[0].cpu().tolist()
    for viewer in env.sim.visualizers:
        if viewer.cfg.visualizer_type == "newton_gl":
            viewer.set_camera_view((position[0] + 3.0, position[1] - 3.0, position[2] + 1.8), position)


def main(argv=None):
    args, overrides = parse_args(argv)
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {checkpoint}")

    import gymnasium as gym

    from isaaclab.app import launch_simulation

    from isaaclab_rl.entrypoints.common import close_env, run_playback
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from s10_locomotion.control_telemetry import PLOT_HELP, ControlTelemetry, write_control_report
    from s10_locomotion.training import create_playback_runner

    env_cfg, agent_cfg = prepare_configs(args, overrides)
    print(f"Task: {args.task}\nCheckpoint: {checkpoint}")
    print("키보드 재생: 20초 자동 종료 해제. 초기 자세·물성·모터 랜덤화는 task 설정을 유지합니다.")
    if (
        issubclass(env_cfg.commands.base_velocity.class_type, (Stage1VelocityCommand, SensorControlCommand))
        and not args.training_map
    ):
        generator = env_cfg.scene.terrain.terrain_generator
        sx, sy = generator.size
        print(
            f"재생 지도: {sx:g}×{sy:g}m 타일 {generator.num_rows}행×{generator.num_cols}열, "
            f"총 {sx * generator.num_rows:g}×{sy * generator.num_cols:g}m(외곽 제외)."
        )
        print("열(+Y): " + " → ".join(generator.sub_terrains) + ". 행(+X): 낮은 난도 → 높은 난도.")
    else:
        print("지도: 원래 학습 지도.")
    noise_on = env_cfg.observations.policy.enable_corruption
    print(f"관측 노이즈: {'활성' if noise_on else '비활성'}")
    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        telemetry = None
        panel = None
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = create_playback_runner(wrapped, agent_cfg)
            infos = runner.load(str(checkpoint), map_location=wrapped.device)
            term = env.unwrapped.command_manager.get_term("base_velocity")
            if isinstance(term, Stage1VelocityCommand) and term.cfg.improved_control:
                from s10_locomotion.training import restore_progress

                state = (infos or {}).get("s10_curriculum")
                if state is None:
                    print("체크포인트에 학습 도달 범위가 없어 초기 명령 범위로 제한합니다.")
                else:
                    restore_progress(env.unwrapped, state)
            policy = runner.get_inference_policy(device=wrapped.device)
            display = None
            if isinstance(term, SensorControlCommand) and hasattr(term, "full_hold"):
                from s10_locomotion.playback_holding import HoldingDisplay

                display = HoldingDisplay(term)
                if getattr(env_cfg, "stage2_revision", None) == 3:
                    print("상태 구  초록 이동 / 노랑 감속 / 파랑 하나 바퀴 고정 / 파랑 둘 안정 유지 / 빨강 회복")
                    print("안정 유지 중에도 다리는 액터가 제어합니다. 바퀴만 PD로 고정합니다.")
                elif env_cfg.stage1_revision in (23, 24, 25, 26, 27, 28):
                    print("상태 구  초록 주행 / 노랑 감속 / 파랑 하나 바퀴 고정 / 파랑 둘 전체 고정 / 빨강 회복")
                else:
                    print("상태 구  초록 주행 / 노랑 감속 / 핑크 바퀴 고정 / 빨강 전체 고정 / 파랑 회복")
            if args.speed_ui and isinstance(term, SensorControlCommand):
                from s10_locomotion.playback_ui import SensorSpeedPanel

                viewer = next(viz for viz in env.unwrapped.sim.visualizers if viz.cfg.visualizer_type == "newton_gl")
                panel = SensorSpeedPanel(term, viewer, display, extended=hasattr(term, "full_hold"))
                panel.attach()
                term.speed_panel = panel
            elif args.speed_ui and isinstance(term, Stage1VelocityCommand):
                from s10_locomotion.playback_ui import SpeedPanel

                viewer = next(viz for viz in env.unwrapped.sim.visualizers if viz.cfg.visualizer_type == "newton_gl")
                panel = SpeedPanel(term, capability_keyboard_limits, viewer, args.raw_commands)
                panel.attach()
                term.speed_panel = panel
                print(
                    "Newton 뷰어 오른쪽의 S10 Keyboard Control 창에서 속도를 설정하세요. "
                    "학습 상한 제한은 기본 해제입니다."
                )
            obs = wrapped.get_observations()
            frame_robot(env.unwrapped)
            command_cfg = env_cfg.commands.base_velocity
            if isinstance(term, SensorControlCommand):
                from s10_locomotion.playback_holding import display_version

                print(CONTROLS.split("기본 속도:")[0])
                unified = hasattr(term, "walk_target")
                version = display_version(env_cfg)
                if unified:
                    print(f"{version}은 Drive로 시작합니다. M 키로 Drive와 Walk를 전환합니다.")
                    print("정지 중 바꾼 모드는 다음 이동 시 적용됩니다. 속도 설정은 모드별로 유지합니다.")
                    if env_cfg.stage2_revision == 3:
                        print("가속 명령은 약 0.4초 동안 높이고 감속과 정지 요청은 즉시 전달합니다.")
                print(f"{version} 일반 키 범위: {sensor_keyboard_ranges(term)}")
                if args.speed_ui:
                    print(f"Play UI 명령 범위 (vx, vy, yaw) {panel.bounds}")
                elif not unified:
                    print(f"Shift 명령 범위 {command_cfg.ranges}")
                if not unified:
                    print("정지·이동 명령은 즉시 적용합니다.")
                if term.cfg.walking:
                    if args.speed_ui and panel.extended:
                        print("Walk UI는 작업 범위를 넘어도 명령을 전달합니다. 주파수·듀티 제한은 유지합니다.")
                    else:
                        print("Walk는 보행 작업 범위에 맞춰 명령을 축소합니다.")
            elif isinstance(
                env.unwrapped.command_manager.get_term("base_velocity"),
                Stage1VelocityCommand,
            ):
                print(CONTROLS.split("기본 속도:")[0])
                print(f"일반 키 범위: {command_cfg.initial_ranges}")
                print(
                    f"Shift 범위: vx={command_cfg.ranges.lin_vel_x}, vy={command_cfg.ranges.lin_vel_y}, "
                    f"yaw={command_cfg.ranges.ang_vel_z}"
                )
                if term.cfg.improved_control:
                    print(f"실제 Shift 범위: {term.final.tolist() if args.untrained_limits else term.limits.tolist()}")
                    if hasattr(term, "keyboard_speed_stages") and not args.untrained_limits:
                        print(
                            f"Shift는 입력 방향별 샘플링 상한을 사용합니다. 종류별 단계: {term.keyboard_speed_stages}"
                        )
                    if getattr(env_cfg, "stage1_revision", None) in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16):
                        print("Shift는 목표 명령 범위입니다. 실제 도달 성능은 고정 완료 평가로 확인하세요.")
                    print(f"명령 전환: {'즉시 변경' if args.raw_commands else '학습 범위의 완충 적용'}")
                    if args.untrained_limits:
                        print("최종 목표 상한은 학습 도달 범위를 넘을 수 있습니다.")
                else:
                    print("기존 정책 재생: 키보드 최종 상한은 학습 도달 범위와 다를 수 있습니다.")
                print(f"주기적 밀침: {'학습 설정 유지' if args.training_disturbances else '비활성'}")
                print("WASD: 카메라 이동. Space: 일시정지 / 재개. Esc: 종료.")
            else:
                print(CONTROLS)
            if isinstance(term, (Stage1VelocityCommand, SensorControlCommand)) and (
                not args.no_control_plots or args.telemetry_output is not None
            ):
                if isinstance(term, SensorControlCommand):
                    from s10_locomotion.sensor_diagnostics import SensorControlTelemetry

                    telemetry = SensorControlTelemetry(env.unwrapped, args.telemetry_output)
                else:
                    telemetry = ControlTelemetry(env.unwrapped, args.telemetry_output)
                if telemetry.output is not None:
                    import json

                    from isaaclab.utils.io import dump_yaml

                    dump_yaml(str(telemetry.output / "env.yaml"), env_cfg)
                    (telemetry.output / "metadata.json").write_text(
                        json.dumps({"checkpoint": str(checkpoint), "task": args.task, "seed": env_cfg.seed}, indent=2)
                    )
                    print(f"제어 기록 저장 경로: {telemetry.output}")
                if not args.no_control_plots:
                    telemetry.attach_live_plots()
                    print(
                        "기본 표시 S10 Speed 패널에서 명령·실제 속도와 정지 상태를 확인하세요. "
                        "실제 속도는 시뮬레이터 진단값이며 Actor 입력이 아닙니다. 상세는 Live Plots에 기록합니다."
                        if isinstance(term, SensorControlCommand)
                        else PLOT_HELP
                    )

            def step():
                nonlocal obs
                if not env.unwrapped.sim.is_running():
                    raise KeyboardInterrupt
                action = policy(obs)
                if telemetry is not None:
                    telemetry.begin(obs, action, policy)
                obs, _, dones, _ = wrapped.step(action)
                if telemetry is not None:
                    telemetry.end(dones)
                policy.reset(dones)
                if display is not None:
                    display.update()
                if panel is not None:
                    panel.show_command(term.command[0].detach().cpu().tolist())

            # 추론만 수행합니다. learn/save/export를 호출하지 않습니다.
            run_playback(step, dt=env.unwrapped.step_dt, args_cli=args, env_cfg=env_cfg)
        finally:
            if panel is not None:
                panel.close()
            close_env(env)
            if telemetry is not None:
                telemetry.close()
                if telemetry.output is not None:
                    if not isinstance(term, SensorControlCommand):
                        write_control_report(telemetry.output)
                    print(f"제어 기록: {telemetry.output}")
