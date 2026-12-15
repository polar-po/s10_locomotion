"""Small reproducible research suite, independent of Isaac Lab."""
import math
import numpy as np

CATEGORIES = ("tracking", "estimator", "gait", "standing", "all")


def research_cases(walking, repeats=3, category="all", detail=False, long_stop=False):
    if category not in CATEGORIES or repeats < 1:
        raise ValueError("invalid category or repeats")
    if category == "gait" and not walking:
        raise ValueError("gait is Walk only")
    linear = (0.15, 0.5, 1.0) if walking else (0.3, 0.8, 1.5)
    yaw = 0.8 if walking else 1.0
    flat = ("flat", 0.0, 0.0)
    terrain = [("low_rough", 0.0, a) for a in (0.005, 0.03)]
    terrain += [("slope", a, 0.0) for a in (5., 10., 15., -5., -10., -15.)]
    cases = []
    def add(name, command, ground=flat, profile="step", duration=20., push=False, tags=("tracking", "estimator")):
        if category != "all" and category not in tags:
            return
        kind, angle, amplitude = ground
        for repeat in range(repeats):
            cases.append(dict(name=name, command=tuple(command), terrain=kind, angle=angle,
                              amplitude=amplitude, repeat=repeat, profile=profile, duration_s=duration,
                              push_s=8.0 if push else None, push_delta_mps=0.12 if push else 0.0,
                              categories=list(tags)))
    tags = ("tracking", "estimator", "gait") if walking else ("tracking", "estimator")
    for sign, name in ((1, "forward"), (-1, "backward")):
        for speed in linear:
            add(name, (sign * speed, 0., 0.), tags=tags)
    for sign, name in ((1, "left"), (-1, "right")):
        for w in (0.3, yaw):
            add(name+"_turn", (0., 0., sign*w), tags=tags)
        add("forward_"+name, (linear[1], 0., sign*yaw/2), tags=tags)
        if walking:
            for v in (0.1, 0.25):
                add(name+"_side", (0., sign*v, 0.), tags=tags)
    add("stop", (0., 0., 0.), tags=("standing", "estimator"))
    add("forward_stop", (linear[1], 0., 0.), tags=("standing", "estimator"))
    add("turn_stop", (0., 0., yaw/2), tags=("standing", "estimator"))
    add("stop_push", (0., 0., 0.), push=True, tags=("standing", "estimator"))
    add("transition", (linear[1], 0., yaw/2), profile="reverse", tags=tags+("standing",))
    add("continuous", (linear[1], 0.15 if walking else 0., yaw/2), profile="sine", tags=tags)
    for ground in terrain:
        add("stop", (0.,0.,0.), ground, tags=("standing","estimator"))
        add("forward", (linear[1],0.,0.), ground, tags=tags)
        if detail:
            add("backward", (-linear[1],0.,0.), ground, tags=tags)
            add("left_turn", (0.,0.,yaw/2), ground, tags=tags)
    if long_stop:
        add("long_stop", (0.,0.,0.), duration=60., tags=("standing","estimator"))
    return cases


def command_at(case, t):
    c = np.asarray(case["command"], dtype=np.float32)
    if t >= case["duration_s"] or t < 2:
        return c * 0
    if case["profile"] == "sine":
        if t >= 16:
            return c * 0
        u = t - 2
        envelope = min(u / 0.5, (16-t)/0.5, 1.)
        return c * envelope * np.sin(2*math.pi*u/6 + np.array([0., math.pi/2, math.pi/3]))
    if case["profile"] == "reverse":
        if t < 8:
            factor = min((t-2)/0.3, 1.)
        elif t < 12:
            factor = max(1-(t-8)/0.3, 0.)
        elif t < 16:
            factor = -min((t-12)/0.3, 1.)
        else:
            factor = -max(1-(t-16)/0.3, 0.)
    else:
        factor = min((t-2)/0.3, 1.) if t < 12 else max(1-(t-12)/0.3, 0.)
    return c * factor
