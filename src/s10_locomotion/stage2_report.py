"""Pooled per-mode and hand-off diagnostics for the shared training summary."""

import math
from collections import defaultdict


def progress(scalars):
    iterations = [i for i, _, _ in scalars.get("Stage2/Events/recovery", ())]
    if not iterations:
        return []
    first, last = min(iterations), max(iterations)
    windows = defaultdict(lambda: defaultdict(float))
    for tag, series in scalars.items():
        if not tag.startswith("Stage2/") or tag.startswith("Stage2/Events/"):
            continue
        for it, value, _ in series:
            if first <= it <= last and math.isfinite(value):
                start = first + (it - first) // 500 * 500
                windows[start][tag.removeprefix("Stage2/")] += value

    motion, switches, stops, ppo = [], [], [], []
    for start, data in sorted(windows.items()):
        label = f"{start}–{min(last, start + 499)}"
        for name in ("Drive", "Walk", "DriveToWalk", "WalkToDrive", "Interrupted", "Initial"):
            values = {k.split("/")[-1]: v for k, v in data.items() if k.startswith(name + "/")}

            def counts(*names, row=values):
                return " / ".join(f"{row[k]:,.0f}" if k in row else "—" for k in names)

            def ratio(key, den, scale=1.0, root=False, row=values):
                if not row.get(den) or key not in row:
                    return "—"
                x = row[key] / row[den]
                return f"{scale * (math.sqrt(max(x, 0)) if root else x):.3f}"

            if values.get("frames"):
                rms = " / ".join(ratio(k + "_sq", "frames", root=True) for k in ("vx", "vy", "yaw"))
                axis = " / ".join(ratio(k + "_sq", k, root=True) for k in ("forward", "backward", "lateral"))
                motion.append(
                    f"| {label} | {name} | {counts('frames')} | {rms} | {axis} | "
                    f"{ratio('turn_yaw_sq', 'turns', root=True)} | {ratio('contact4', 'frames', 100)} / "
                    f"{ratio('contact_le2', 'frames', 100)} / {ratio('contact_match', 'frames', 100)} | "
                    f"{ratio('hipx_sq', 'frames', root=True)} | {ratio('flips', 'axis_ticks', 1e6)} | "
                    f"{ratio('terrain', 'frames')} |"
                )
            if any(
                values.get(k)
                for k in ("starts", "complete", "aborted", "failed", "censored", "alive_2s", "lost_2s", "censored_2s")
            ):
                peaks = " / ".join(
                    ratio("peak_" + key, "complete")
                    for key in ("speed_error", "yaw_error", "tilt_rad", "torque_nm", "target_jump_rad", "acceleration")
                )
                switches.append(
                    f"| {label} | {name} | {counts('starts', 'complete', 'aborted', 'failed', 'censored')} | "
                    f"{ratio('seconds', 'complete')} | {counts('alive_2s', 'lost_2s', 'censored_2s')} | {peaks} |"
                )
            if any(
                values.get(k) for k in ("stops", "wheel", "full", "recovery", "returned", "start_drive", "start_walk")
            ):
                stops.append(
                    f"| {label} | {name} | {counts('stops', 'wheel', 'full', 'full_by_5s')} | "
                    f"{counts('recovery', 'returned')} | {counts('start_drive', 'start_walk')} |"
                )
            if name in ("Drive", "Walk") and all(
                f"PPO/{name}/{key}_rows" in data for key in ("actor", "critic", "full")
            ):
                ppo.append(
                    f"| {label} | {name} | "
                    + " / ".join(f"{data[f'PPO/{name}/{key}_rows']:,.0f}" for key in ("actor", "critic", "full"))
                    + " |"
                )
    return [
        "",
        "## Stage2 V1 이동과 인계",
        "",
        "Drive와 Walk의 이동 통계는 전환 중인 표본을 제외한다. 각 축 오차 단위는 m/s, rad/s다. "
        "접촉 일치는 현재 위상에서 요구한 네 접촉 여부가 모두 맞은 비율이다. 반전은 200 Hz에서 축 100만 틱당 건수다.",
        "",
        "| 회차 | 상태 | 이동 표본 | vx/vy/yaw RMS | 전진/후진/횡이동 RMS | 회전 yaw RMS | "
        "4점/2점 이하/일치 % | HipX RMS Nm | 반전 | 난도 |",
        "|---|---|---:|---|---|---:|---|---:|---:|---:|",
        *motion,
        "",
        "완료는 보행 진폭과 명령 인계가 끝난 사건이다. 실제 거동은 접촉·추종과 완료 후 2초 생존으로 확인한다. "
        "사건은 회차 경계를 넘을 수 있다. 중단은 정지 또는 새 전환 명령이며 관측 종료에는 시간 제한이 포함된다. "
        "학습 종료 시 진행 중인 전환과 2초 추적은 미결로 남는다. "
        "피크는 완료된 전환별 50 Hz 최대값의 평균이다. 각가속도는 다리 관절속도의 20 ms 차분이다.",
        "",
        "| 회차 | 방향 | 시작/완료/중단/실패/관측 종료 | 평균 s | 2초 생존/실패/관측 종료 | "
        "피크 선속도 오차/회전 오차/기울기 rad/토크 Nm/다리 목표 변화 rad/각가속도 rad/s² |",
        "|---|---|---|---:|---|---|",
        *switches,
        "",
        "자연 정지의 각 사건을 발생 회차에 기록한다. Interrupted는 전환 중 정지다. "
        "정지 전 모드가 바뀌면 마지막 인계 방향을 표기한다. 준비된 정지와 외란 전용 구간은 아래 공통 진단에서 본다.",
        "",
        "| 회차 | 정지 직전 | 정지/바퀴/전체/5초 이내 전체 | 회복/복귀 | 주행/보행 재출발 |",
        "|---|---|---|---|---|",
        *stops,
        "",
        "| 회차 | 관측 모드 | Actor / Critic / 전체 잠금 유효 표본 |",
        "|---|---|---|",
        *ppo,
        "",
        "모드별 KL, entropy, advantage, Critic 오차는 TensorBoard의 `Stage2/PPO`에서 확인한다. "
        "아래 기존 보행 진단의 형상과 무릎 통계는 보행 모드만 집계한다.",
    ]
