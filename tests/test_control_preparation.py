"""CPU-only tests for the optional control preparation helpers."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from s10_locomotion.playback_ui import slider_command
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
