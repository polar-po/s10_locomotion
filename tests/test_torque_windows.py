"""CPU-only tests with synthetic waveforms. No simulator or project policy."""

from contextlib import ExitStack
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from s10_locomotion.drive_diagnostics import JOINTS, WalkReversals
from s10_locomotion.torque_diagnostic import MotorTrace, motor_condition, rollout, set_condition
from s10_locomotion.torque_windows import DT, SIDE, ReversalWindows

pytestmark = pytest.mark.unit


def frame(t, torque):
    n = torque.shape[0]
    j = torch.ones_like(torque)
    return dict(
        leg_torque_applied=torque,
        leg_requested=torque,
        leg_target=j,
        leg_d=torque,
        leg_p=j * 0,
        leg_q=j * t,
        leg_qd=j * float(t) * DT,
        strength=j,
        kp=j * 80,
        kd=j * 1.5,
        force_w=torch.ones(n, 4, 3),
        mode=torch.zeros(n, dtype=torch.long),
        swing=torch.zeros(n, 4, dtype=torch.bool),
        command=torch.zeros(n, 3),
        gait=torch.zeros(n, 4),
        terrain=torch.zeros(n, 2, dtype=torch.long),
    )


def native(count):
    return dict(large_torque_flips=count, **{f"flip_{j}": count if i == 8 else 0 for i, j in enumerate(JOINTS)})


def finish(rec, count):
    return rec.finish(native(count), dict(condition="A", description="test"))


@pytest.mark.parametrize("trigger", [1, 19, 20, 39, 40, 59, 60, 61, 92, 119, 122])
def test_ring_wrap_and_edges(tmp_path, trigger):
    rec = ReversalWindows(tmp_path, 3, "cpu", 2, 44)
    with torch.inference_mode():
        for t in range(123):
            torque = torch.zeros(3, 12)
            if t in range(trigger - 1, trigger + 3):
                torque[0, 8] = (-1) ** t * 21
            torque[1, 8] = (-1) ** t * 20  # exactly 20 is not a hit
            rec.push(frame(t, torque))
        count = min(3, 123 - trigger)
        report = finish(rec, count)
    assert report["windows"] == 1 and report["valid_pairs_per_axis"] == 3 * 122
    assert report["by_joint"]["hl_knee"]["longest_run_ticks"] == count
    assert report["by_joint"]["hl_knee"]["starts"] == 1
    with np.load(rec.directory / "event_0000.npz") as z:
        assert z["tick"] == trigger and z["axis"] == 8 and z["flip"][SIDE, 0, 8]
        assert z["leg_q"][SIDE, 0, 8] == trigger
        assert z["offset_ms"][[0, -1]].tolist() == [-100, 100]
        times = trigger + np.arange(-SIDE, SIDE + 1)
        valid = (times >= 0) & (times < 123)
        np.testing.assert_array_equal(z["valid"][:, 0], valid)
        np.testing.assert_allclose(z["leg_q"][valid, 0, 8], times[valid])
        assert np.isnan(z["leg_q"][~valid]).all()
        assert z["leg_qdd_backward"][SIDE, 0, 8] == pytest.approx(1.0, abs=2e-5)
        assert len(z["env_id"]) == (2 if valid.all() else 1)
        if valid.all():
            assert not z["flip"][:, 1].any()


def test_episode_reset_no_crossing(tmp_path):
    rec = ReversalWindows(tmp_path, 2, "cpu", 3, 0)
    for tick in range(80):
        torque = torch.zeros(2, 12)
        torque[0, 8] = 21 if tick in (28, 31, 34) else -21 if tick in (29, 32, 35) else 0
        rec.push(frame(tick, torque))
        if tick == 31:
            rec.reset_done(torch.tensor([True, False]))
    report = finish(rec, 2)
    assert report["episodes_with_reversals"] == 2 and report["full_windows"] == 0
    assert report["valid_pairs_per_axis"] == 157
    with np.load(rec.directory / "event_0000.npz") as z:
        assert z["valid"][SIDE + 2, 0] and not z["valid"][SIDE + 3, 0]
    with np.load(rec.directory / "event_0001.npz") as z:
        assert z["tick"] == 35 and z["episode"][SIDE, 0, 0] == 1
        assert not z["valid"][SIDE - 4, 0]
        assert not z["force_valid"][SIDE - 3, 0] and np.isnan(z["force_w"][SIDE - 3, 0]).all()
        assert np.isnan(z["leg_qdd_backward"][SIDE - 3, 0]).all()


def test_bounded_sampling_and_counter_guard(tmp_path):
    rec = ReversalWindows(tmp_path, 5, "cpu", 3, 1)
    for t in range(180):
        torque = torch.zeros(5, 12)
        torque[:, 8] = 21 * (-1) ** t
        rec.push(frame(t, torque))
        if t % 12 == 11:
            rec.reset_done(torch.ones(5))
    with pytest.raises(RuntimeError, match="disagree"):
        finish(rec, 0)
    result = finish(rec, 5 * 15 * 11)
    assert result["episodes_with_reversals"] == 75
    assert result["references"] == 0 and result["windows"] == 3
    assert len(list(rec.directory.glob("*.npz"))) == 3


def test_no_hit_and_nonfinite(tmp_path):
    rec = ReversalWindows(tmp_path, 1, "cpu", 1, 1)
    rec.push(frame(0, torch.ones(1, 12)))
    assert finish(rec, 0)["windows"] == 0
    rec.push(frame(1, torch.full((1, 12), float("inf"))))
    with pytest.raises(RuntimeError, match="Non-finite"):
        finish(rec, 0)


def test_evaluation_overrides():
    def event():
        return NS(params={})

    cfg = NS(
        events=NS(
            randomize_rigid_body_mass=event(),
            randomize_rigid_body_mass_base=event(),
            randomize_rigid_body_inertia=event(),
            randomize_com_positions=event(),
            randomize_rigid_body_material=event(),
        )
    )
    set_condition(cfg, "C")
    assert not cfg.events.randomize_com_positions.params
    assert cfg.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] == (0.0, 0.0)
    assert cfg.events.randomize_rigid_body_inertia.params["inertia_distribution_params"] == (1.0, 1.0)
    assert not hasattr(cfg, "_evaluation_noise_sensor")
    set_condition(cfg, "F")
    assert cfg._evaluation_noise_sensor == "none"
    assert cfg.events.randomize_com_positions.params["com_range"]["x"] == (0.0, 0.0)
    motor = NS(random_stiffness=torch.ones(2, 12), random_damping=torch.ones(2, 12), motor_strength=torch.rand(2, 12))
    strength = motor.motor_strength.clone()
    env = NS(
        scene={"robot": NS(actuators={"joint": motor})},
        cfg=NS(scene=NS(robot=NS(actuators={"joint": NS(stiffness=80.0, damping=1.5)}))),
    )
    motor_condition(env, "A")
    assert torch.all(motor.random_stiffness == 1.0)
    motor_condition(env, "D")
    assert torch.all(motor.random_stiffness == 80.0) and torch.all(motor.random_damping == 1.5)
    assert torch.equal(strength, motor.motor_strength)


def fake_motors():
    n = 2
    ones = torch.ones(n, 12)
    motor = NS(
        flip_limit=20,
        applied_target=ones,
        random_stiffness=80 * ones,
        random_damping=1.5 * ones,
        motor_strength=ones,
        pos_bias=0 * ones,
        positions_delay_buffer=NS(time_lags=torch.zeros(n)),
        t_n_vel=torch.ones(n, 1),
        reversals=NS(mode=torch.zeros(n, dtype=torch.long)),
    )
    leg = NS(motor=motor, order=list(reversed(range(12))), processed_actions=ones)
    names = [f"{j}_joint" for j in JOINTS] + [f"{x}_wheel_joint" for x in ["fl", "fr", "hl", "hr"]]
    wheel = NS(joint_names=names[12:][::-1], t_n_vel=torch.ones(n, 1))
    data = NS(
        joint_pos=torch.zeros(n, 16),
        root_quat_w=torch.zeros(n, 4),
        root_lin_vel_b=torch.zeros(n, 3),
        root_ang_vel_b=torch.zeros(n, 3),
    )
    scene = {"contact_forces": NS(data=NS(net_forces_w=torch.ones(n, 4, 3)))}
    term = NS(
        _env=NS(action_manager=NS(get_term=lambda _: leg), scene=scene),
        robot=NS(joint_names=names, actuators={"joint": motor, "wheel": wheel}, data=data),
        device="cpu",
        leg_ids=list(range(12)),
        wheel_joint_ids=list(range(12, 16)),
        contact_ids=list(range(4)),
    )
    return term, motor, wheel


def test_both_callback_orders_and_logical_axis_order(tmp_path):
    n = 2
    rec = ReversalWindows(tmp_path, n, "cpu", 2, 44)
    ones = torch.ones(n, 12)
    term, motor, wheel = fake_motors()
    trace = MotorTrace(term, rec)
    trace.policy = {k: v for k, v in frame(0, ones).items() if k in ("command", "gait", "swing", "terrain")}
    with ExitStack() as hooks:
        trace.attach(hooks)
        for t in range(50):
            torque = torch.zeros_like(ones)
            torque[0, 3] = 23 if t == 28 else -24 if t == 29 else 0
            wheel_t = torch.arange(4).expand(n, 4)
            for act in (motor, wheel) if t % 2 else (wheel, motor):
                values = torque if act is motor else wheel_t
                act.diagnostic_callback(None, 0 * values, values, values, values, 1.5 * ones)
    assert not hasattr(motor, "diagnostic_callback") and not hasattr(wheel, "diagnostic_callback")
    finish(rec, 1)
    with np.load(rec.directory / "event_0000.npz") as z:
        assert z["leg_torque_applied"][SIDE, 0, 8] == -24
        assert z["wheel_torque_applied"][SIDE, 0].tolist() == [3, 2, 1, 0]


@pytest.mark.parametrize("condition", ("A", "B", "D", "KD", "KP"))
def test_clock_and_native_counter_with_frozen_mock(tmp_path, condition):
    term, motor, wheel = fake_motors()
    leg = term._env.action_manager.get_term("joint_pos")
    motor.reversals = WalkReversals(motor.applied_target, leg.order, DT)
    motor.flip_count = torch.zeros((), dtype=torch.long)
    motor.last_torque = torch.zeros(2, 12)
    term.controller = NS(state=torch.zeros(2, dtype=torch.long))
    term.surface = torch.zeros(2, dtype=torch.long)
    term.full_hold = NS(
        active=torch.zeros(2, dtype=torch.bool), leg_action=leg, p={"nominal_kp": 80.0, "nominal_kd": 1.5}
    )
    term.stop = torch.zeros(2, dtype=torch.bool)
    term.preparing = term.stop.clone()
    term.phase, term.gait_frequency, term.gait_duty, term.gait_amplitude = torch.ones(4, 2)
    term.command = torch.ones(2, 3)
    term.dynamic_gait_reference = lambda: (torch.zeros(2, 4, dtype=torch.bool), None)
    live = {
        f"gait_leg_{direction}_{leg}_{key}": torch.tensor(1.0)
        for direction in ("forward", "backward")
        for leg in ("hl", "hr")
        for key in ("frames", "knee_abs", "hipx_sq")
    }
    term.coverage = NS(
        live=live,
        values=torch.ones(3, 1, 1),
        fields={"move_seconds": 0, "vx_square_seconds": 1, "yaw_square_seconds": 2},
    )

    class Scene(dict):
        terrain = NS(terrain_levels=torch.zeros(2), terrain_types=torch.zeros(2))

    term._env.scene = Scene(term._env.scene)
    term._env.scene["robot"] = term.robot
    term._env.cfg = NS(scene=NS(robot=NS(actuators={"joint": NS(stiffness=80.0, damping=1.5)})))
    motor.random_stiffness[0] = 61.0
    motor.random_damping[0] = 1.76
    motor.motor_strength = torch.tensor([0.9, 1.1]).reshape(2, 1).expand(-1, 12)
    fix_kp = condition in ("KP", "D")
    fix_kd = condition in ("KD", "D")
    stepcount = 0

    def step(action):
        nonlocal stepcount
        assert torch.all(action == (0.0 if condition == "B" else 1.0))
        assert motor.random_stiffness[0].eq(80 if fix_kp else 61).all()
        assert motor.random_damping[0].eq(1.5 if fix_kd else 1.76).all()
        if stepcount >= 48:
            assert motor.random_stiffness[1].eq(80 if fix_kp else 87).all()
            assert motor.random_damping[1].eq(1.5 if fix_kd else 1.2).all()
        assert motor.motor_strength[0].eq(0.9).all() and motor.motor_strength[1].eq(1.1).all()
        count = motor.reversals
        count.begin(term)
        for _ in range(4):
            motor.applied_effort = torch.zeros(2, 12)
            motor.applied_effort[0, 3] = 25 if stepcount == 24 else -23 if stepcount == 25 else 0
            v = motor.applied_effort
            motor.computed_effort = v
            motor.diagnostic_callback(None, 0 * v, 0 * v, v, v, motor.random_damping)
            hit = (v * motor.last_torque < 0) & (v.abs() > 20) & (motor.last_torque.abs() > 20)
            count.sample_pd(hit, motor, 0 * v, 0 * v)
            count.sample(hit, motor.applied_target)
            motor.flip_count.add_(hit.sum())
            motor.last_torque.copy_(v)
            wheel.diagnostic_callback(None, None, v[:, :4], None, v[:, :4], None)
            stepcount += 1
        done = torch.tensor([False, stepcount == 48])
        if stepcount == 48:
            # An automatic reset resamples both gains after the last physics tick.
            motor.random_stiffness[1] = 87.0
            motor.random_damping[1] = 1.2
            count.reset([1])
        return torch.ones(2, 12), None, done, None

    wrapper = NS(num_envs=2, device="cpu", unwrapped=term._env, get_observations=lambda: torch.zeros(2, 12), step=step)
    algo = NS(
        act=lambda obs: torch.ones(2, 16), transition=NS(distribution_params=[torch.zeros(2, 16)], clear=lambda: None)
    )
    runner = NS(env=wrapper, device="cpu", alg=algo)
    args = NS(output=tmp_path, max_events=5, steps=15, seed=1, condition=condition)
    fixed = {"kp": 80.0 if fix_kp else None, "kd": 1.5 if fix_kd else None}
    result = rollout(runner, term, args, dict(condition=condition, description="synthetic", fixed_leg_gains=fixed))
    ranges = result["leg_gain_ranges"]
    assert ranges["kp"]["varying_axes"] == (0 if fix_kp else 12)
    assert ranges["kd"]["varying_axes"] == (0 if fix_kd else 12)
    assert ranges["kp"]["max"] == (80.0 if fix_kp else 87.0)
    assert ranges["kd"]["min"] == pytest.approx(1.5 if fix_kd else 1.2)
    assert ranges["strength"]["varying_axes"] == 12
    assert result["native"]["flip_hl_knee"] == 1 and result["ticks"] == 60
    assert result["motion"]["vx_rmse"] == 1.0
    assert result["full_windows"] == 1 and result["references"] == 1


def test_split_cohorts_and_first_target(tmp_path):
    rec = ReversalWindows(tmp_path, 1, "cpu", 3, 7)
    for tick in range(120):
        torque = torch.zeros(1, 12)
        age = tick % 60
        if 17 <= age <= 22 or 29 <= age <= 30:
            torque[0, 8] = 21 * (-1) ** age
        data = frame(tick, torque)
        data["leg_target_before_delay"] = torch.ones_like(torque)
        if tick == 0:
            data["leg_target"].zero_()
        rec.push(data)
        if tick == 59:
            rec.reset_done(torch.tensor([True]))
    result = finish(rec, 12)
    assert result["initial"]["hits"] == result["auto"]["hits"] == 2
    assert result["initial"]["valid_pairs_per_axis"] == result["auto"]["valid_pairs_per_axis"] == 19
    assert result["steady"]["hits"] == 8 and result["steady"]["valid_pairs_per_axis"] == 80
    assert result["steady"]["by_joint"]["hl_knee"]["starts"] == 4
    assert result["steady"]["by_joint"]["hl_knee"]["longest_run_ticks"] == 3
    assert result["first_target"]["initial"] == dict(samples=1, all_zero=1, mismatch=1)
    assert result["first_target"]["auto"] == dict(samples=1, all_zero=0, mismatch=0)
    assert result["steady_windows"] == 2 and result["windows"] == 4
    assert result["bursts"]["qualifying"] == 0  # first run started during startup
    assert sorted(row["tick"] for row in rec.rows.values()) == [18, 30, 78, 90]


@pytest.mark.parametrize("end", ["complete", "reset", "end_of_trace"])
def test_later_burst_crosses_ring_and_never_crosses_reset(tmp_path, end):
    rec = ReversalWindows(tmp_path, 2, "cpu", 4, 0)
    begin, length = 85, 60
    n = begin + length if end == "end_of_trace" else 180
    for tick in range(n):
        torque = torch.zeros(2, 12)
        if tick in (0, 1, 34, 35, 151, 152) or begin - 1 <= tick < begin + length:
            torque[0, 8] = (-1) ** tick * 21
        rec.push(frame(tick, torque))
        if end == "reset" and tick == begin + length + 2:
            rec.reset_done(torch.tensor([True, False]))
    result = finish(rec, length + 2 + (n > 152))
    # The reversal at 152 is a new startup event only in the reset case.
    assert result["windows"] == 2 + (end == "reset") and result["steady_windows"] == 1
    assert result["bursts"] == dict(
        minimum_ticks=4, qualifying=1, saved=1, complete=int(end == "complete"), longest_ticks=60
    )
    with np.load(tmp_path / "bursts/burst_0000.npz") as z:
        assert z["tick"] == begin and z["axis"] == 8
        times = np.arange(begin - SIDE, begin + length + {"complete": SIDE, "reset": 3, "end_of_trace": 0}[end])
        np.testing.assert_array_equal(z["leg_q"][:, 0, 8], times)
        assert z["flip"][SIDE : SIDE + length, 0, 8].all() and not z["episode"].any()
        assert z["offset_ms"][-1] == (times[-1] - begin) * 5
    assert end in (tmp_path / "bursts.csv").read_text()


def test_sustained_ranking_and_trace_tail(tmp_path):
    rec = ReversalWindows(tmp_path, 2, "cpu", 1, 3)
    for tick in range(120):
        torque = torch.zeros(2, 12)
        if 19 <= tick < 24 or 39 <= tick < 48 or tick >= 109:
            torque[0, 8] = (-1) ** tick * 25
        rec.push(frame(tick, torque))
    result = finish(rec, 22)
    assert result["bursts"] == dict(minimum_ticks=4, qualifying=3, saved=1, complete=0, longest_ticks=10)
    with np.load(tmp_path / "bursts/burst_0000.npz") as z:
        assert z["tick"] == 110 and z["flip"][SIDE:, 0, 8].all()


def test_high_kd_control_and_exposure(tmp_path):
    rec = ReversalWindows(tmp_path, 4, "cpu", 2, 7)
    for tick in range(100):
        torque = torch.zeros(4, 12)
        torque[0, 8] = 21 * (-1) ** tick
        data = frame(tick, torque)
        data["gait"][:, 1] = 1
        data["swing"][:, 2:] = True
        data["kd"][:, 8] = 1.7
        data["leg_q"][:, 8::3] = 0.7
        data["force_w"][2, 2, 1] = 4
        data["mode"][3] = 2
        rec.push(data)
    result = finish(rec, 99)
    assert result["steady_knee_bins"]["high_open"]["hl"] == dict(ticks=160, hits=80, starts=0)
    assert result["steady_knee_bins"]["high_open"]["hr"]["ticks"] == 0
    assert result["steady_knee_bins"]["low_open"]["hr"]["ticks"] == 240
    assert result["controls"] == dict(hl=2, hr=0)
    for path in (tmp_path / "controls").glob("*.npz"):
        with np.load(path) as z:
            assert z["env_id"].tolist() == [1] and z["axis"] == 8
            assert not z["flip"].any() and z["valid"].all()


def test_joint_and_mode_counts_against_offline_pairs(tmp_path):
    # Independent oracle for strictly >20 Nm pairs, asynchronous resets and
    # mode changes. Also exercise the real report writer with all three schemas.
    from s10_locomotion.drive_diagnostics import MODES
    from s10_locomotion.torque_comparison import compare

    rng = np.random.default_rng(3)
    n, ticks = 5, 152
    torque = rng.choice([-21.0, -20.0, 0.0, 20.0, 21.0], size=(ticks, n, 12))
    modes = rng.integers(len(MODES), size=(ticks, n))
    reset = np.zeros((ticks, n), dtype=bool)
    reset[::4] = rng.random((ticks // 4, n)) < 0.12
    reset[0] = True
    age = np.arange(ticks)[:, None]
    age = age - np.maximum.accumulate(np.where(reset, age, 0), axis=0)
    hits = np.zeros_like(torque, dtype=bool)
    hits[1:] = (torque[1:] * torque[:-1] < 0) & (np.minimum(abs(torque[1:]), abs(torque[:-1])) > 20)
    hits[reset] = False
    by_axis = hits.sum((0, 1))
    counters = {f"flip_{j}": int(value) for j, value in zip(JOINTS, by_axis, strict=True)}
    counters["large_torque_flips"] = int(by_axis.sum())
    for key in "ABD":
        output = tmp_path / key
        output.mkdir()
        rec = ReversalWindows(output, n, "cpu", 2, 7)
        for t in range(ticks):
            if t:
                rec.reset_done(torch.from_numpy(reset[t]))
            f = frame(t, torch.from_numpy(torque[t]).float())
            f["mode"] = torch.from_numpy(modes[t])
            f["leg_target_before_delay"] = f["leg_target"]
            rec.push(f)
        meta = dict(
            condition=key,
            description="synthetic",
            checkpoint="fake",
            leg_order=JOINTS,
            iteration=6999,
            seed=3,
            num_envs=n,
            physics_dt_s=DT,
            policy_dt_s=4 * DT,
            policy_steps=ticks // 4,
            policy_updates=0,
            threshold_nm=20,
            task="Research-S10-Stage1V27-Walk",
            terrain_sha256="t",
            events_sha256="e",
            checkpoint_events_sha256="e",
            skip_nonintegrated_leg_write=True,
            motion={},
        )
        summary = rec.finish(counters, meta)
        assert summary["first_target"]["initial"]["samples"] == n
        assert summary["first_target"]["auto"]["samples"] == reset.sum() - n
        for index, mode in enumerate(MODES):
            actual = summary["steady_by_mode"][mode]
            include = (modes == index) & (age >= SIDE)
            assert actual["valid_pairs_per_axis"] == include.sum()
            assert list(actual["by_joint"].values()) == hits[include].sum(0).tolist()
    assert "D/report.md" in compare(tmp_path)
