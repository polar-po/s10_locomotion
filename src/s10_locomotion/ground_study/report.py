"""Paired, held-out contact evaluation. Exclude flight, uncertain edges and invalid references."""

import numpy as np

from .data import TERRAINS
from .geometry import MODES


def degrees(a, b):
    return np.rad2deg(2 * np.arcsin(np.clip(0.5 * np.linalg.norm(a - b, axis=-1), 0, 1)))


def fmt(values, fn=np.mean):
    return f"{fn(values):.3f}" if len(values) else "—"


def top_risk(errors, scores):
    if scores is None or not len(errors):
        return "—"
    # Same coverage for every score. Fractional tie weight avoids order-dependent results.
    k = max(1, round(0.8 * len(errors)))
    cutoff = np.partition(scores, -k)[-k]
    above, tied = scores > cutoff, scores == cutoff
    return f"{100 * (((errors[above] > 3).sum() + (k - above.sum()) * (errors[tied] > 3).mean()) / k):.2f}"


def transitions(truth, valid, same):
    # Stable 100 ms before and 200 ms after a >5 deg change in a loaded wheel.
    jumps = degrees(truth[1:], truth[:-1]) > 5
    events = []
    for prev, wheel in np.argwhere(jumps & same[:, None]):
        start = prev + 1
        if start < 5 or start + 10 > len(truth):
            continue
        if not same[start - 5 : start + 9].all() or not valid[start - 5 : start + 10, wheel].all():
            continue
        if (degrees(truth[start - 5 : start, wheel], truth[prev, wheel]) <= 1.0).all() and (
            degrees(truth[start : start + 10, wheel], truth[start, wheel]) <= 1.0
        ).all():
            events.append((start, wheel))
    return events


def comparison(test, predictions, saved):
    ids = test["ids"]
    data = {k: v[ids].numpy() for k, v in test.items() if k not in ("x", "ids")}
    truth = data["target"]
    mask = data["ok"] & data["valid_a"][:, None] & np.isfinite(data["filtered"]).all(1)[:, None]
    if not mask.any():
        raise ValueError("No common valid wheel samples for comparison")
    same = (np.diff(data["episode"]) == 0) & (np.diff(ids.numpy()) == 1)
    groups = [("전체", np.ones(len(mask), bool))]
    groups.extend((name, data["terrain"] == i) for i, name in enumerate(TERRAINS))
    groups.extend((name, data["mode"] == i) for i, name in enumerate(MODES))
    if "actor_noise" in data:
        groups.extend((f"정책 잡음 {value}", data["actor_noise"] == value) for value in (0, 1))
    supports = data["contact"].sum(1)
    all_known = data["contact_ok"].all(1)
    groups.extend((f"{i}점 지지", all_known & (supports == i)) for i in (1, 2, 3, 4))
    methods = {}
    for name, key in (("A", "base"), ("B", "filtered")):
        methods[name] = (
            np.broadcast_to(data[key][:, None], truth.shape),
            np.broadcast_to(data["score_" + name.lower()][:, None], mask.shape),
        )
    for model, result in predictions.items():
        score = result.get("score")
        methods[model] = result["normal"].numpy(), score.numpy() if score is not None else None
        if "selected" in result:
            methods[model + "-raw"] = result["unweighted"].numpy(), None
    table = []
    details = []
    extra = []
    events = transitions(truth, mask, same)
    for noise in (0, 1):
        selected = data["noise"] == noise
        known = data["contact_ok"] & selected[:, None]
        true = data["contact"][known]
        extra.append(
            f"- 교란 {noise} · 접촉 판정 불일치 {int((~data['contact_ok'][selected]).sum())}개 · "
            f"비접촉 {int((~true).sum())}개 · 공통 비교 가능 {mask[selected].sum()} / "
            f"법선 정답 유효 {data['ok'][selected].sum()} / 하중 지지 확인 {true.sum()}개"
        )
        step = (data["terrain"] == TERRAINS.index("step"))[:, None]
        on_step = step & known & data["contact"]
        extra.append(
            f"- 교란 {noise} · 단차 접촉 중 법선 제외 {int((on_step & ~data['ok']).sum())}/{int(on_step.sum())}개"
        )
        if "plane_target" in data:
            for k in ("A", "B"):
                normal = methods[k][0][:, 0]
                for count_support in (3, 4):
                    use = (
                        selected
                        & data["plane_ok"]
                        & all_known
                        & (supports == count_support)
                        & (data["ok"].sum(1) == count_support)
                        & mask.any(1)
                    )
                    angle = degrees(normal[use], data["plane_target"][use])
                    extra.append(
                        f"- {k} 교란 {noise} · {count_support}점 공통 지지면 MAE {fmt(angle)}° · {len(angle)} 프레임"
                    )
        for name, result in predictions.items():
            if "logit" not in result:
                continue
            labels = result["logit"].numpy() >= 0
            pred = labels[known]
            tp = (true & pred).sum()
            denom = true.sum() + pred.sum()
            f1 = f"{2 * tp / denom:.4f}" if denom else "—"
            for label, positive in (("접촉", True), ("비접촉", False)):
                chosen = true == positive
                recall = fmt(100.0 * (pred[chosen] == positive))
                extra.append(f"- {name} 교란 {noise} · {label} 재현율 {recall}% · {int(chosen.sum())} 표본")
            paired = same[:, None] & known[1:] & known[:-1]
            for change, title in ((True, "착지"), (False, "이탈")):
                event = paired & (data["contact"][1:] == change) & (data["contact"][:-1] != change)
                for offset in (0, 1):
                    correct = (labels[offset : offset + len(event)] == data["contact"][offset : offset + len(event)])[
                        event
                    ]
                    extra.append(
                        f"- {name} 교란 {noise} · {title} {'직후' if offset else '직전'} 검출 "
                        f"{int(correct.sum())}/{len(correct)}"
                    )
            extra.append(
                f"- {name} 교란 {noise} · 접촉 F1 {f1} · 비접촉 검출 {int((~true & ~pred).sum())}/{int((~true).sum())}"
            )

        for model, (normals, confidence) in methods.items():
            err = degrees(normals, truth)
            scoring = data["ok"] if model in predictions else mask
            if not np.isfinite(err[scoring]).all():
                raise ValueError(f"Invalid prediction in {model}")

            # Resolve both normals in the same local rolling/lateral frame.
            def component(axis, prediction=normals):
                def tilt(n):
                    return np.arctan2((n * data[axis]).sum(2), (n * data["base"][:, None]).sum(2))

                difference = tilt(prediction) - tilt(truth)
                return np.rad2deg(np.abs(np.arctan2(np.sin(difference), np.cos(difference))))

            roll, side = component("roll"), component("side")
            for title, group in groups:
                use = mask & (selected & group)[:, None]
                v = err[use]
                risk = top_risk(v, confidence[use] if confidence is not None else None)
                p95 = fmt(v, lambda x: np.percentile(x, 95))
                row = (
                    f"| {noise} | {model} | {title} | {len(v)} | {fmt(v)} | {p95} | "
                    f"{fmt(roll[use])} | {fmt(side[use])} | {risk} |"
                )
                (table if title == "전체" else details).append(row)
            if model in predictions:
                use = mask & selected[:, None]
                if "selected" in predictions[model]:
                    use_correction = predictions[model]["selected"].numpy()
                    base_err = degrees(methods["B"][0], truth)
                    raw_err = degrees(predictions[model]["unweighted"].numpy(), truth)
                    paired = same[:, None] & known[1:] & known[:-1]
                    contact = data["contact"]
                    landing = np.zeros_like(mask)
                    leaving = np.zeros_like(mask)
                    landing[1:] = paired & contact[1:] & ~contact[:-1]
                    leaving[:-1] = paired & contact[:-1] & ~contact[1:]
                    for title, edge in (("착지 직후", landing), ("이륙 직전", leaving)):
                        valid = use & edge
                        extra.append(
                            f"- {model} 교란 {noise} · {title} 보정 {(valid & use_correction).sum()}/{valid.sum()} · "
                            f"B / 항상 보정 / 선택 보정 MAE {fmt(base_err[valid])}° / "
                            f"{fmt(raw_err[valid])}° / {fmt(err[valid])}°"
                        )
                    for title, group in groups:
                        eligible = use & group[:, None]
                        chosen = eligible & use_correction
                        if eligible.any():
                            extra.append(
                                f"- {model} 교란 {noise} · {title} 보정 {chosen.sum()}/{eligible.sum()} · "
                                f"보정한 표본에서 B 대비 MAE 증감 {fmt((err - base_err)[chosen])}° · "
                                f"악화 {int((chosen & (err > base_err)).sum())}개"
                            )
                if "unweighted" in predictions[model] and confidence is not None:
                    raw = degrees(predictions[model]["unweighted"].numpy(), truth)
                    gating = "selected" in predictions[model]
                    operation = "선택" if gating else "가중"
                    score_label = "선택 점수" if gating else "보정 이득"
                    extra.append(f"- {model} 교란 {noise} · {operation} 전후 MAE {fmt(raw[use])}° / {fmt(err[use])}°")
                    bins = np.minimum((confidence * 4).astype(int), 3)
                    extra.append(
                        f"  - {score_label} 0부터 0.25 간격 MAE° (표본)  "
                        + " / ".join(
                            f"{fmt(err[use & (bins == i)])} ({int((use & (bins == i)).sum())})" for i in range(4)
                        )
                    )
                delta = err - degrees(methods["B"][0], truth)
                ids_ep, idx = np.unique(data["episode"][use.any(1)], return_inverse=True)
                if len(ids_ep):
                    rows = use.any(1)
                    sums = np.bincount(idx, weights=np.where(use, delta, 0).sum(1)[rows])
                    episode_counts = np.bincount(idx, weights=use.sum(1)[rows])
                    paired_delta = sums / episode_counts
                    extra.append(
                        f"- {model} 교란 {noise} · B 대비 에피소드 평균 차이 {fmt(paired_delta)}° · "
                        f"개선 {int((paired_delta < 0).sum())}/{len(paired_delta)}"
                    )
                extra.append(f"- {model} 교란 {noise} · 유효 법선 전체 MAE {fmt(err[data['ok'] & selected[:, None]])}°")
            full = (data["mode"] == 4) & selected
            pair = mask[1:] & mask[:-1] & (same & full[1:] & full[:-1])[:, None]
            jitter = degrees(normals[1:], normals[:-1])[pair]
            delays = []
            count = 0
            for t, w in events:
                if selected[t]:
                    count += 1
                    good = err[t : t + 10, w] <= 3
                    hits = np.flatnonzero(good[:-2] & good[1:-1] & good[2:])
                    if hits.size:
                        delays.append(20 * hits[0])
            extra.append(
                f"- {model} 교란 {noise} · 전체 고정 연속 프레임 각도 변화 평균 {fmt(jitter)}° · "
                f"지형 변화 추종 {len(delays)}/{count} · 성공 지연 중앙값 {fmt(delays, np.median)} ms"
            )
    header = [
        "| 교란 | 모델 | 조건 | 바퀴 표본 | MAE° | P95° | 구름° | 횡° | 상위 80% 중 오차 >3° (%) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines = [
        "# S10 지면 추정기 비교",
        "",
        "최종 평가 배치 전용. 교란 0과 1은 같은 궤적에 추가한 추정기 입력 잡음 배율이다.",
        "접촉 법선은 하중과 접촉점 정합 검사를 통과한 표본에서 비교했다. 구름·횡 성분은 A의 접평면 기준이다.",
        "상위 80%는 각 조건에서 신뢰 점수 순으로 뽑았다. J는 접촉과 개선 예측 확률의 곱을 쓴다. "
        "나머지 점수는 보정 이득 또는 기구학 신뢰도다. "
        "공통 지지면은 실제 접촉 중심에 맞춘 평면을 기준으로 A와 B만 별도 채점한다.",
        "",
        *header,
        *table,
        "",
        "## 접촉과 응답",
        "",
        "접촉은 법선 하중 3 N 초과로 판정하고 힘 센서와 판정이 다른 바퀴는 제외한다.",
        "표는 A·B 모두 계산 가능한 공통 표본으로 비교한다. 학습 모델은 유효 법선 전체 MAE도 표시한다.",
        "급변은 전 5·후 10프레임 안정 구간 사이 5° 초과 변화다.",
        "추종은 3° 이내 3프레임 연속의 시작 시점으로 측정했다. 0/0은 관측 기회가 없다는 뜻이다.",
        "",
        *extra,
        "",
        "## 검증 배치 선택과 CPU 연산",
        "",
        "시간은 입력 처리와 출력 조립을 제외한 단일 MLP 순전파 200회 평균이다. 다른 작업의 영향을 받는다.",
        "",
    ]
    for name, s in saved.items():
        lines.append(f"- {name} · epoch {s['epoch']} · 검증 MAE {s['validation_mae']:.3f}° · {s['forward_us']:.1f} µs")
    return "\n".join(lines + ["", "## 세부 지형과 상태", "", *header, *details, ""])
