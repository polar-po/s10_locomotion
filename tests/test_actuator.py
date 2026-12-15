"""CPU 텐서로 지연·토크 포화·부분 reset을 검증합니다."""

import pytest
import torch

from isaaclab.utils.types import ArticulationActions

from s10_locomotion.actuator.PDActuator import RandomPDActuator, RandomPDActuatorCfg


def actuator(delay=0):
    cfg = RandomPDActuatorCfg(
        joint_names_expr=[".*"],
        actuator_effort_limit=50.0,
        actuator_velocity_limit=25.0,
        stiffness=80.0,
        damping=2.0,
        min_delay=delay,
        max_delay=delay,
        motor_strength=(1.1, 1.1),
        PD_random_range=(1.0, 1.0),
        pos_bias_range=(0.0, 0.0),
        t_n_vel_range=(0.5, 0.5),
    )
    result = RandomPDActuator(cfg, joint_names=["a", "b"], joint_ids=slice(None), num_envs=4, device="cpu")
    result.reset(None)
    return result


def compute(model, position):
    return model.compute(
        ArticulationActions(
            joint_positions=torch.full((4, 2), position),
            joint_velocities=torch.zeros(4, 2),
            joint_efforts=torch.full((4, 2), 123.0),
        ),
        torch.zeros(4, 2),
        torch.zeros(4, 2),
    ).joint_efforts


def test_motor_strength_applied_after_saturation_and_feedforward_omitted():
    model = actuator()
    # Deep 원본은 50 Nm 포화 뒤 1.1 배를 적용하므로 55 Nm가 됩니다.
    torch.testing.assert_close(compute(model, 10.0), torch.full((4, 2), 55.0))
    torch.testing.assert_close(compute(model, 0.0), torch.zeros(4, 2))


def test_torque_speed_curve_allows_braking_at_speed_limit():
    model = actuator()
    model._joint_vel[:] = torch.tensor([[25.0, -25.0]])
    torch.testing.assert_close(model._clip_effort(torch.full((4, 2), 100.0)), torch.tensor([[0.0, 50.0]]).repeat(4, 1))
    torch.testing.assert_close(
        model._clip_effort(torch.full((4, 2), -100.0)), torch.tensor([[-50.0, 0.0]]).repeat(4, 1)
    )


def test_command_delay_keeps_previous_target():
    model = actuator(delay=1)
    compute(model, 0.0)
    torch.testing.assert_close(compute(model, 1.0), torch.zeros(4, 2))
    torch.testing.assert_close(compute(model, 0.0), torch.full((4, 2), 55.0))


@pytest.mark.parametrize("ids", [None, slice(None), slice(1, 4, 2), [1, 3], torch.tensor([1, 3])])
def test_reset_accepts_new_framework_selectors(ids):
    model = actuator()
    model.motor_strength.fill_(0)
    model.reset(ids)
    expected = torch.zeros(4, 2)
    expected[slice(None) if ids is None else ids] = 1.1
    torch.testing.assert_close(model.motor_strength, expected)


def test_stage1_gain_event_updates_the_effort_path_in_same_episode():
    from types import SimpleNamespace

    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    from s10_locomotion.tasks.locomotion.config.s10.events import SynchronizedActuatorGains

    model = actuator()
    model.random_stiffness.fill_(56.0)  # nominal 80 × 현재 reset의 자체 배율 0.7
    model.random_damping.fill_(1.4)
    data = SimpleNamespace(
        joint_stiffness=SimpleNamespace(torch=torch.zeros(4, 2)), joint_damping=SimpleNamespace(torch=torch.zeros(4, 2))
    )
    asset = SimpleNamespace(data=data, actuators={"joint": model}, device="cpu", num_joints=2)
    env = SimpleNamespace(scene={"robot": asset}, num_envs=4, device="cpu")
    asset_cfg = SceneEntityCfg("robot")
    params = dict(
        asset_cfg=asset_cfg,
        stiffness_distribution_params=(0.85, 0.85),
        damping_distribution_params=(1.15, 1.15),
        operation="scale",
    )
    event = SynchronizedActuatorGains(EventTermCfg(func=SynchronizedActuatorGains, mode="reset", params=params), env)
    event(env, torch.tensor([1, 3]), **params)
    torch.testing.assert_close(model.random_stiffness[[1, 3]], torch.full((2, 2), 80 * 0.7 * 0.85))
    torch.testing.assert_close(model.random_damping[[1, 3]], torch.full((2, 2), 2 * 0.7 * 1.15))
    torch.testing.assert_close(model.random_stiffness[[0, 2]], torch.full((2, 2), 56.0))
    effort = compute(model, 0.01)
    torch.testing.assert_close(effort[[1, 3]], torch.full((2, 2), 80 * 0.7 * 0.85 * 0.01 * 1.1))
    torch.testing.assert_close(effort[[0, 2]], torch.full((2, 2), 56 * 0.01 * 1.1))


@pytest.mark.parametrize("hold", (1, 2, 5))
def test_sampled_pd_holds_final_torque_and_delays_only_on_pd_ticks(hold):
    from s10_locomotion.sampled_pd import SampledPD

    model = actuator(delay=1)
    records = []
    model.sampled_pd_experiment = SampledPD(hold, lambda data, tick: records.append((data.clone(), tick)))

    def step(position, velocity=0.0):
        return model.compute(
            ArticulationActions(joint_positions=torch.full((4, 2), position),
                                joint_velocities=torch.zeros(4, 2),
                                joint_efforts=torch.zeros(4, 2)),
            torch.zeros(4, 2), torch.full((4, 2), velocity),
        ).joint_efforts.clone()

    for _ in range(hold):
        torch.testing.assert_close(step(0.0), torch.zeros(4, 2))
    for _ in range(hold):
        torch.testing.assert_close(step(1.0), torch.zeros(4, 2))
    first = step(0.0)
    torch.testing.assert_close(first, torch.full((4, 2), 55.0))
    # Change actual velocity within the held interval. No re-clipping or PD.
    for _ in range(hold - 1):
        torch.testing.assert_close(step(10.0, 25.0), first)
    assert model.sampled_pd_experiment.updates == 3
    assert [tick for _, tick in records] == [i % hold == 0 for i in range(3 * hold)]
    model.reset(torch.tensor([1, 3]))  # policy-aligned reset is allowed
    assert model.sampled_pd_experiment.calls == 3 * hold
    if hold > 1:
        step(0.0)
        with pytest.raises(RuntimeError, match="reset during"):
            model.reset(None)
