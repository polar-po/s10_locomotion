"""실제 manager의 slice 전달 경로를 CPU에서 재현합니다. 시뮬레이션은 생성하지 않습니다."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import CommandManager, RewardManager

from s10_locomotion.tasks.locomotion.mdp.commands import (
    UniformThresholdVelocityCommand,
    UniformThresholdVelocityCommandCfg,
)
from s10_locomotion.tasks.locomotion.mdp.rewards import RotationGaitSymmetry


def reward_term():
    # reset에 필요한 상태만 만듭니다. 센서·환경 생성과 무관한 회귀 테스트입니다.
    term = RotationGaitSymmetry.__new__(RotationGaitSymmetry)
    term.contact_buffer = torch.arange(4 * 4 * 6, dtype=torch.float32).reshape(4, 4, 6) + 1
    term.buffer_idx = 3
    term.buffer_filled = True
    return term


@pytest.mark.parametrize(
    "env_ids, selected",
    [
        (None, [0, 1, 2, 3]),
        (slice(None), [0, 1, 2, 3]),
        (slice(1, 4, 2), [1, 3]),
        (slice(0, 0), []),
        (torch.tensor([1, 3]), [1, 3]),
        (torch.tensor([], dtype=torch.long), []),
    ],
)
def test_reward_reset_only_clears_selected_histories(env_ids, selected):
    term = reward_term()
    expected = term.contact_buffer.clone()
    expected[selected] = 0
    term.reset(env_ids)
    torch.testing.assert_close(term.contact_buffer, expected)
    # 부분 reset에서도 다른 환경과 공유하는 버퍼 포인터는 유지합니다.
    assert term.buffer_idx == 3 and term.buffer_filled


def test_reward_manager_full_reset_forwards_slice_without_failure():
    term = reward_term()
    manager = RewardManager.__new__(RewardManager)
    manager._resolve_terms_handle = None
    manager._env = SimpleNamespace(max_episode_length_s=20.0)
    manager._term_names = ["rotation_gait_symmetry"]
    manager._episode_sum_buf = torch.ones(4, 1)
    manager._class_term_cfgs = [SimpleNamespace(func=term)]
    extras = manager.reset()
    assert torch.count_nonzero(term.contact_buffer) == 0
    assert torch.count_nonzero(manager._episode_sum_buf) == 0
    torch.testing.assert_close(extras["Episode_Reward/rotation_gait_symmetry"], torch.tensor(0.05))


def command_term():
    cfg = UniformThresholdVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 6.0),
        ranges=UniformThresholdVelocityCommandCfg.Ranges(lin_vel_x=(-1, 1), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-1, 1)),
    )
    env = SimpleNamespace(
        num_envs=4,
        device="cpu",
        step_dt=0.02,
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda _: None)),
        scene={"robot": SimpleNamespace(find_joints=lambda _: ([2, 5, 8, 11], []))},
    )
    cfg.debug_vis = False
    term = UniformThresholdVelocityCommand(cfg, env)
    term.vel_command_b.fill_(99.0)
    term.command_counter.fill_(5)
    for value in term.metrics.values():
        value.fill_(2.0)
    term._metric_step_counter.fill_(2)
    return term


@pytest.mark.parametrize(
    "env_ids, selected",
    [
        (None, [0, 1, 2, 3]),
        (slice(None), [0, 1, 2, 3]),
        (slice(1, 4, 2), [1, 3]),
        (torch.tensor([1, 3]), [1, 3]),
    ],
)
def test_command_reset_resamples_selected_environments(env_ids, selected):
    term = command_term()
    term.reset(env_ids)
    unselected = [i for i in range(4) if i not in selected]
    assert (term.command_counter[selected] == 1).all()
    assert (term.command_counter[unselected] == 5).all()
    assert (term.vel_command_b[selected].abs() < 99).all()
    assert (term.vel_command_b[unselected] == 99).all()
    for value in term.metrics.values():
        assert (value[selected] == 0).all()
        assert (value[unselected] == 2).all()


def test_command_manager_full_reset_forwards_slice_without_failure():
    term = command_term()
    manager = CommandManager.__new__(CommandManager)
    manager._resolve_terms_handle = None
    manager._terms = {"base_velocity": term}
    extras = manager.reset()
    assert (term.command_counter == 1).all()
    assert torch.isfinite(term.vel_command_b).all()
    assert extras["Metrics/base_velocity/base_z"] == 1.0
