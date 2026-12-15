"""CPU-only tests for the optional control preparation helpers."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from s10_locomotion.playback_ui import SpeedPanel, slider_command
from s10_locomotion.physics_diagnostics import configure_control_variant, spectrum_metrics, sweep_cases

BOUNDS = ((-1.5, 1.5), (-0.25, 0.25), (-1, 1))
SPEEDS = (0.8, 0.4, 0.12, 0.2, 0.3, 0.6)


@pytest.mark.parametrize("keys, expected", [
    ({"i","u"}, (0.8,0,0.3)), ({"k","l","o"}, (-0.4,-0.2,-0.6)),
    ({"i","k"}, (0,0,0)), ({"x","i"}, (0,0,0)), (set(), (0,0,0)),
])
def test_slider(keys, expected):
    assert slider_command(keys, SPEEDS, BOUNDS) == pytest.approx(expected)


def test_disabled_y_and_limit():
    assert slider_command({"j"}, SPEEDS, ((-0.5,0.5),(0,0),(-0.4,0.4))) == (0,0,0)
    assert slider_command({"i"}, SPEEDS, ((-0.5,0.5),(0,0),(-0.4,0.4))) == (0.5,0,0)


def test_delay_and_control_period():
    act = NS(min_delay=0,max_delay=3,damping=0.8)
    event = NS(params={"initial_delay":{"wheel":1},"final_delay":{"wheel":3}})
    cfg = NS(sim=NS(dt=0.005,render_interval=4),decimation=4,
             scene=NS(robot=NS(actuators={"wheel":act})),events=NS(randomize_actuator_gains=event))
    configure_control_variant(cfg,0.0025,0.4)
    assert cfg.decimation == cfg.sim.render_interval == 8
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.02)
    assert act.max_delay == 6 and act.damping == 0.4
    assert event.params["initial_delay"]["wheel"] == 2
    with pytest.raises(ValueError):
        configure_control_variant(cfg,0.003)


def test_nyquist():
    x = np.tile([13.5,-9.0],200)[:,None]
    metrics = spectrum_metrics(x,0.005)
    assert metrics["peak_hz"][0] == pytest.approx(100)
    assert metrics["near_nyquist_power_fraction"][0] == pytest.approx(1)
    assert metrics["mean_radps"][0] == pytest.approx(2.25)


def test_cases_order():
    cases = sweep_cases(False,2)
    assert len(cases) == 48
    assert [c["angle"] for c in cases[::12]] == [0,3,5,8]

def test_panel_defaults_to_requested_speed_and_optional_limit():
    keys = {"i"}
    viewer = NS(is_key_down=keys.__contains__)
    term = NS(cfg=NS(ranges=NS(lin_vel_x=(-1.5,1.5),lin_vel_y=(0,0),ang_vel_z=(-1,1)),
                    initial_ranges=((-0.5,0.5),(0,0),(-0.4,0.4)),improved_control=True),
              keyboard_speed_stages={})
    panel = SpeedPanel(term, lambda term, request: term.cfg.initial_ranges, viewer)
    panel.set_value(0, 1.5)
    assert panel.target(term) == (1.5,0,0)
    assert panel.outside
    panel.limit = True
    assert panel.target(term) == (0.5,0,0)
    panel.limit = False
    keys.add("x")
    assert panel.target(term) == (0,0,0)
    keys.remove("x")
    assert panel.target(term) == (0,0,0)
    keys.clear()
    assert panel.target(term) == (0,0,0)
    keys.add("i")
    assert panel.target(term) == (1.5,0,0)

def test_fixed_evaluation_has_one_incline_config_per_column():
    from s10_locomotion.evaluation import configure_evaluation
    from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v15 import S10Stage1DriveV15EnvCfg

    cfg = S10Stage1DriveV15EnvCfg()
    cases = sweep_cases(False, 2)
    configure_evaluation(cfg, cases, transition=True)
    generator = cfg.scene.terrain.terrain_generator
    configs = list(generator.sub_terrains.values())
    assert generator.curriculum
    assert generator.num_cols == len(configs) == len(cases) == 48
    assert [c.angle_degrees for c in configs] == [case["angle"] for case in cases]
    assert sum(c.proportion for c in configs) == pytest.approx(1.0)


@pytest.mark.parametrize("dt,hold", [(0.005,1),(0.0025,2),(0.001,5)])
def test_fixed_pd_preserves_delay_ticks_and_policy(dt, hold):
    act = NS(min_delay=1,max_delay=3,damping=0.8)
    event = NS(params={"initial_delay":{"wheel":1},"final_delay":{"wheel":3}})
    cfg = NS(sim=NS(dt=0.005,render_interval=4),decimation=4,
             scene=NS(robot=NS(actuators={"wheel":act})),events=NS(randomize_actuator_gains=event))
    assert configure_control_variant(cfg, dt, 0.8, 0.005) == hold
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.02)
    assert cfg.decimation // hold == 4
    assert act.min_delay == 1 and act.max_delay == 3
    assert event.params["final_delay"]["wheel"] == 3


def test_common_frequency_band_uses_physical_frequency_not_nyquist_fraction():
    from s10_locomotion.sampled_pd import band_rms
    for dt in (0.005, 0.0025, 0.001):
        time = np.arange(round(0.5 / dt)) * dt
        x = np.cos(2 * np.pi * 90 * time)
        assert band_rms(x, dt) == pytest.approx(2 ** -0.5)
        assert band_rms(np.cos(2 * np.pi * 10 * time), dt) < 1e-12


@pytest.mark.parametrize("name,substeps,dt,hold", [
    ("A_FIXED", 2, 0.005, 1), ("S4", 4, 0.005, 1), ("S10", 10, 0.005, 1),
    ("C_FIXED", 2, 0.0025, 2), ("E_FIXED", 2, 0.001, 5),
])
def test_solver_substep_variants_preserve_original_physics_parameters(name, substeps, dt, hold):
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
    from s10_locomotion.physics_diagnostics import (
        FIXED_PD_VARIANTS, FIXED_PD_SUBSTEPS, configure_solver_substeps, solver_timing,
    )
    physics = NewtonCfg(num_substeps=2, collision_decimation=0,
                         solver_cfg=MJWarpSolverCfg(integrator="implicitfast", use_mujoco_contacts=False))
    wheel = NS(min_delay=0, max_delay=3, damping=0.8)
    cfg = NS(sim=NS(dt=0.005, physics=physics, use_newton_actuators=False, render_interval=4),
             decimation=4, scene=NS(robot=NS(actuators={"wheel":wheel})),
             events=NS(randomize_actuator_gains=None))
    before = physics.to_dict()
    assert FIXED_PD_SUBSTEPS[name] == substeps
    assert configure_control_variant(cfg, *FIXED_PD_VARIANTS[name], pd_dt=0.005) == hold
    configure_solver_substeps(cfg, substeps)
    assert physics.to_dict() == {**before, "num_substeps": substeps}
    timing = solver_timing(cfg)
    assert timing["solver_dt"] == pytest.approx(dt / substeps)
    assert timing["collision_decimation"] == 0
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.02)
    assert wheel.max_delay == 3 and wheel.damping == 0.8


def test_solver_substep_rejects_changed_collision_schedule():
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
    from s10_locomotion.physics_diagnostics import configure_solver_substeps
    physics = NewtonCfg(num_substeps=2, collision_decimation=1,
                         solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False))
    cfg = NS(sim=NS(physics=physics, use_newton_actuators=False))
    with pytest.raises(ValueError, match="collision pipeline"):
        configure_solver_substeps(cfg, 4)
    assert physics.num_substeps == 2
