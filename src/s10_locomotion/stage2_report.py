"""Pooled per-mode and hand-off diagnostics for the shared training summary."""

import math
from collections import defaultdict


def progress(scalars, revision=1):
    active = revision == 3
    row_groups = ("actor", "critic", "stable_actor" if active else "full")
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
    stable, gradients = [], []
    sampled = defaultdict(lambda: defaultdict(list))
    if active:
        for name in ("surrogate_norm", "smooth_norm", "cosine"):
            for i, v, _ in scalars.get("Stage2/PPO/Gradient/" + name, ()):
                if first <= i <= last and math.isfinite(v):
                    sampled[first + (i - first) // 500 * 500][name].append(v)
    for start, data in sorted(windows.items()):
        label = f"{start}–{min(last, start + 499)}"
        if active and start in sampled:
            stats = sampled[start]
            cells = [
                f"{sum(stats[k]) / len(stats[k]):.4g}" if stats.get(k) else "—"
                for k in ("surrogate_norm", "smooth_norm", "cosine")
            ]
            gradients.append(
                f"| {label} | {len(stats['surrogate_norm'])} / {len(stats['cosine'])} | " + " | ".join(cells) + " |"
            )
        for name in ("Drive", "Walk", "DriveToWalk", "WalkToDrive", "Interrupted", "Initial", "Stable"):
            values = {k.split("/")[-1]: v for k, v in data.items() if k.startswith(name + "/")}

            def counts(*names, row=values):
                return " / ".join(f"{row[k]:,.0f}" if k in row else "—" for k in names)

            def ratio(key, den, scale=1.0, root=False, row=values):
                if not row.get(den) or key not in row:
                    return "—"
                x = row[key] / row[den]
                return f"{scale * (math.sqrt(max(x, 0)) if root else x):.3f}"

            if name == "Stable":
                if active and values:
                    stable.append(
                        f"| {label} | {counts('frames', 'anchored_frames')} | "
                        f"{ratio('leg_speed_sq', 'frames', root=True)} | "
                        f"{ratio('leg_torque_sq', 'frames', root=True)} | {ratio('target_jump', 'jump_frames')} | "
                        f"{ratio('pose_drift_rad', 'anchored_frames')} | "
                        f"{ratio('over_release', 'anchored_frames', 100)} |"
                    )
                continue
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
            if name in ("Drive", "Walk") and all(f"PPO/{name}/{key}_rows" in data for key in row_groups):
                ppo.append(
                    f"| {label} | {name} | "
                    + " / ".join(f"{data[f'PPO/{name}/{key}_rows']:,.0f}" for key in row_groups)
                    + " |"
                )
    return [
        "",
        f"## Stage2 V{revision} 이동과 인계",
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
        "| 회차 | 정지 직전 | 정지/바퀴/안정/5초 이내 안정 | 회복/복귀 | 주행/보행 재출발 |"
        if active
        else "| 회차 | 정지 직전 | 정지/바퀴/전체/5초 이내 전체 | 회복/복귀 | 주행/보행 재출발 |",
        "|---|---|---|---|---|",
        *stops,
        "",
        "| 회차 | 관측 모드 | Actor / Critic / 안정 중 Actor 유효 표본 |"
        if active
        else "| 회차 | 관측 모드 | Actor / Critic / 전체 잠금 유효 표본 |",
        "|---|---|---|",
        *ppo,
        *(
            [
                "",
                "### 바퀴 잠금 중 다리 제어",
                "",
                "안정 상태에도 다리 12축은 Actor가 제어한다. 각속도와 토크는 안정 중 12축 RMS다. "
                "목표 변화는 연속 표본의 최대 축 변화량 평균이다. 첫 안정 자세 대비 편차는 바퀴 잠금이 "
                "끝날 때까지 재조정을 포함한 모든 표본에서 구한다. 기준 초과는 이 편차가 재조정 각도 기준 "
                "이상인 시간 비율이며 실제 전환 건수와 구분한다.",
                "",
                "| 회차 | 안정 / 첫 안정 이후 표본 | 각속도 rad/s | 토크 Nm | 목표 변화 rad | 편차 rad | 기준 초과 % |",
                "|---|---|---:|---:|---:|---:|---:|",
                *stable,
                "",
                "PPO 대리 손실과 가중 부드러움 손실의 Actor 기울기를 업데이트 25회마다 첫 미니배치에서 "
                "기록한다. 아래는 클리핑 전 크기와 코사인 유사도의 구간 평균이다. 한쪽 크기가 0이면 유사도를 제외한다.",
                "",
                "| 회차 | 크기 / 유사도 표본 | PPO | 부드러움 | 코사인 |",
                "|---|---|---:|---:|---:|",
                *gradients,
            ]
            if active
            else []
        ),
        "",
        "모드별 KL, entropy, advantage, Critic 오차는 TensorBoard의 `Stage2/PPO`에서 확인한다. "
        "아래 기존 보행 진단의 형상과 무릎 통계는 보행 모드만 집계한다.",
    ]
