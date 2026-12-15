"""원래 RSL-RL 로그 형식을 유지하며 터미널의 상세 지표 행만 선택합니다."""

import builtins
from types import FunctionType, MethodType

# 전체 세부 지표는 원래 Logger가 TensorBoard에 그대로 기록합니다.
CONSOLE_COMMAND_METRICS = frozenset(
    {
        "error_vel_xy",
        "error_vel_yaw",
        "tracking_pass",
        "forward_tracking_pass",
        "backward_tracking_pass",
        "turn_tracking_pass",
        "combined_tracking_pass",
        "sideways_tracking_pass",
        "standing_contacts",
        "walking_pass",
        "contact_wheel_speed",
        "invalid_height_rays",
    }
)

V10_CONSOLE_METRICS = frozenset(
    {
        "error_vel_xy",
        "error_vel_yaw",
        "tracking_pass",
        "turn_tracking_pass",
        "combined_tracking_pass",
        "standing_contacts",
        "invalid_height_rays",
        "outside_task_tile",
        "walking_pass",
    }
)
V11_CONSOLE_METRICS = V10_CONSOLE_METRICS | {
    "posture_stop_geometry_x_error_m",
    "posture_stop_stance_length_m",
    "posture_stop_geometry_pass",
    "posture_stop_posture_pass",
    "posture_stop_wheel_pass",
}
V12_CONSOLE_METRICS = V11_CONSOLE_METRICS | {
    "posture_stop_front_width_m",
    "posture_stop_rear_width_m",
}


def select_compact_console_metrics(message, previous_stages, metrics=V10_CONSOLE_METRICS):
    """v10: 보상은 전부, 커리큘럼은 변화한 행만 원래 형식으로 표시합니다."""
    lines = []
    for line in select_console_metrics(message, metrics=metrics).splitlines(keepends=True):
        label, _, value = line.strip().partition(":")
        if label.startswith("Metrics/") and label.rsplit("/", 1)[-1] not in metrics:
            continue
        if label.startswith("Curriculum/"):
            current = float(value)
            previous = previous_stages.get(label, 0.0)
            previous_stages[label] = current
            if current == previous:
                continue
        if label.startswith("Episode_Termination/"):
            standard = {"time_out", "illegal_contact", "bad_orientation_2"}
            if label.rsplit("/", 1)[-1] not in standard and float(value) == 0:
                continue
        lines.append(line)
    return "".join(lines)


def select_console_metrics(message, metrics=CONSOLE_COMMAND_METRICS):
    """선택한 행은 공백·숫자·ANSI·개행까지 원문 그대로 반환합니다."""
    lines = []
    for line in message.splitlines(keepends=True):
        label = line.strip().partition(":")[0]
        if label.startswith("Metrics/"):
            if label.rsplit("/", 1)[-1] not in metrics:
                continue
        elif label.startswith("Curriculum/"):
            parts = label.split("/")
            # 명령별 두 단계와 외란 진행도를 표시하고 지형별 세부 표는 숨깁니다.
            if not (
                (
                    len(parts) == 4
                    and (
                        parts[-1] in ("speed_stage", "terrain_stage", "transition_stage")
                        or parts[-1].endswith("_terrain_stage")
                    )
                )
                or (len(parts) == 3 and parts[-1] == "disturbance_progress")
            ):
                continue
        elif label.startswith(("Mean velocity_rollout_bias_", "Mean velocity_context_")):
            # 학생 추정기 RMSE는 남기고 축별 bias는 TensorBoard에서 확인합니다.
            continue
        lines.append(line)
    return "".join(lines)


def _console_print(*values, **kwargs):
    if len(values) == 1 and isinstance(values[0], str):
        values = (select_console_metrics(values[0]),)
    builtins.print(*values, **kwargs)


def repeat_console_episode_metrics(message, previous_rows):
    """새 종료 통계가 없는 iteration에는 직전 표시값만 다시 출력합니다."""
    lines = message.splitlines(keepends=True)
    current = [
        line for line in lines if line.strip().startswith(("Episode_Reward/", "Metrics/", "Episode_Termination/"))
    ]
    if current:
        previous_rows[:] = current
    elif previous_rows:
        for index, line in enumerate(lines):
            if line.strip() and set(line.strip()) == {"-"}:
                lines[index:index] = previous_rows
                break
    return "".join(lines)


def configure_training_console(logger, revision=9):
    """해당 Logger.log의 print만 교체합니다. stdout·외부 패키지는 수정하지 않습니다.

    원본 함수의 계산/기록/서식을 그대로 실행하고, 마지막 print에만 행 선택을
    적용합니다. 별도의 함수 전역 사전을 사용하므로 다른 logger에도 영향이 없습니다.
    """
    if getattr(logger, "_s10_console_selected", False):
        return
    selected_print = _console_print
    if revision in (10, 101, 11, 12, 13, 14, 15, 16):
        previous_stages = {}
        previous_episode_rows = []
        metrics = (
            V12_CONSOLE_METRICS
            if revision in (12, 13, 14, 15, 16)
            else V11_CONSOLE_METRICS
            if revision == 11
            else V10_CONSOLE_METRICS
        )

        def selected_print(*values, **kwargs):
            if len(values) == 1 and isinstance(values[0], str):
                message = select_compact_console_metrics(values[0], previous_stages, metrics=metrics)
                values = (repeat_console_episode_metrics(message, previous_episode_rows),)
            builtins.print(*values, **kwargs)

        # Lab의 extras['log']는 리셋 사이에 같은 dict를 반환합니다. 새 dict만 수집하여
        # 마지막 종료 표본을 다음 수십 스텝의 새 표본처럼 반복 집계하지 않습니다.
        original_step = logger.process_env_step
        last_log = None

        def process_env_step(self, rewards, dones, extras, intrinsic_rewards=None):
            nonlocal last_log
            current = extras.get("log")
            if current is not None:
                if current is last_log:
                    extras = {key: value for key, value in extras.items() if key != "log"}
                else:
                    last_log = current
            return original_step(rewards, dones, extras, intrinsic_rewards)

        logger.process_env_step = MethodType(process_env_step, logger)
    original = logger.log.__func__
    scoped = FunctionType(
        original.__code__,
        original.__globals__ | {"print": selected_print},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    scoped.__kwdefaults__ = original.__kwdefaults__
    logger.log = MethodType(scoped, logger)
    logger._s10_console_selected = True
