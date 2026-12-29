"""CPU-only Stage2 checks on batched sensor, command and contact tensors."""

import inspect

import pytest
import test_stage1_v26 as v26
import torch

from isaaclab.managers import ObservationManager

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.tasks.locomotion.config.s10.stage1 import rewards_v26
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v26 import S10Stage1DriveV26EnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v28 import S10Stage1WalkV28EnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.stop_spawn import (
    StopScenarioRootReset,
    StopSurfaceTerrainGeneratorCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage2 import rewards_v1
from s10_locomotion.tasks.locomotion.config.s10.stage2.commands import UnifiedCommand, UnifiedControl
from s10_locomotion.tasks.locomotion.config.s10.stage2.curriculum import mode_terrain_levels
from s10_locomotion.tasks.locomotion.config.s10.stage2.env_cfg_v1 import S10Stage2V1EnvCfg

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage2V1-Unified"
BLENDED = ("track_lin_vel_xy_exp", "orientation", "posture", "turn_geometry")
DRIVE = ("drive_contact", "turning_support")
WALK = ("trot_contact", "swing_clearance", "swing_shortfall", "contact_motion", "passive_wheel")


def config(kind="Walk"):
    return resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=("env.balanced_training=true", "env.deceleration_noise_scale=0.05")
    )


def test_stage2_config_and_shared_terms():
    cfg, agent = config()
    cfg.validate()
    terrain = cfg.scene.terrain.terrain_generator
    cfg.validate()  # Revalidation must not install a second generator or change the command source.
    assert terrain is cfg.scene.terrain.terrain_generator and isinstance(terrain, StopSurfaceTerrainGeneratorCfg)
    assert cfg.events.randomize_reset_base.func is StopScenarioRootReset
    assert cfg.curriculum.terrain_levels.func is mode_terrain_levels
    assert cfg.stage1_revision == 28 and cfg.stage2_revision == 1 and cfg.turn_mirror_factor == 3
    assert agent.experiment_name == "s10_stage2_v1_unified" and agent.max_iterations == 5000
    c = cfg.commands.base_velocity
    assert c.walking and c.class_type is UnifiedCommand
    assert (c.ranges.lin_vel_x, c.ranges.lin_vel_y, c.ranges.ang_vel_z) == ((-1.5, 1.5), (-0.25, 0.25), (-1.0, 1.0))
    walk = S10Stage1WalkV28EnvCfg()
    drive = S10Stage1DriveV26EnvCfg()

    def active(env):
        return {k for k, v in vars(env.rewards).items() if getattr(v, "weight", 0)}

    assert active(cfg) == active(walk) | active(drive)
    for name in active(cfg):
        r = getattr(cfg.rewards, name)
        ref = getattr((drive if name in DRIVE else walk).rewards, name)
        assert r.weight == ref.weight
        if name in DRIVE + BLENDED:
            assert r.func.__module__ == rewards_v1.__name__
            assert set(list(inspect.signature(r.func).parameters)[1:]) == set(r.params)
        else:
            assert r.to_dict() == ref.to_dict()
    play = S10Stage2V1EnvCfg()
    play.commands.base_velocity.class_type = UnifiedControl
    play.validate()
    assert play.commands.base_velocity.class_type is UnifiedControl


def test_mode_sampler_guards_and_legacy_validation():
    cfg = S10Stage2V1EnvCfg()
    cfg.mode_schedule = (500, 500, 1000)
    with pytest.raises(ValueError, match="mode_schedule"):
        cfg.validate()
    cfg.mode_schedule = (500, 1500, 3000)
    for invalid in ((0, 0, 0.4, 0.4, 0.2), (0.5, 0.5), (0.5, 0.5, -0.1, 0.1, 0), (0.5, 0.5, 0, 0, 0.1)):
        cfg.mode_fractions = invalid
        with pytest.raises(ValueError, match="mode_fractions"):
            cfg.validate()
    walk = S10Stage1WalkV28EnvCfg()
    walk.rewards.drive_contact = cfg.rewards.drive_contact
    with pytest.raises(ValueError, match="gait-specific"):
        walk.validate()
    walk.rewards.drive_contact = None
    walk.rewards.posture = cfg.rewards.posture
    with pytest.raises(ValueError, match="V28"):
        walk.validate()


@pytest.fixture
def batch(monkeypatch):
    monkeypatch.setattr(v26, "config", config)
    env, t, *_ = v26.fixture(monkeypatch)
    t.stop.zero_()
    t.controller.state.fill_(t.controller.MOVING)
    t.vel_command_b[:] = torch.tensor([0.45, 0.0, 0.5])
    t.gait.phase.fill_(0.8)
    t.gait.amplitude[:] = torch.tensor([0.0, 0.25, 0.75, 1.0])
    # Opposite requests at the two endpoints catch accidental gating by intent.
    t.walk_requested[:] = torch.tensor([True, False, True, False])
    d = t.robot.data
    d.joint_pos.torch[:, t.leg_ids[2::3]] = 0
    d.projected_gravity_b.torch[:] = torch.tensor([0.20, 0.0, -0.9798])
    d.body_link_lin_vel_w.torch[..., 0] = 0.081
    d.body_pos_w.torch[:, 2:, 1] = torch.tensor([0.01, -0.01])
    env.scene["contact_forces"].data.net_forces_w_history.torch[..., 2] = torch.tensor([0.0, 8.0, 8.0, 0.0])
    env.common_step_counter += 1
    return env, t


def score(env, rewards, name):
    r = getattr(rewards, name)
    return r.func(env, **r.params) * r.weight


def test_actor_critic_observe_intent_and_progress_separately(batch):
    env, t = batch
    obs = ObservationManager(env.cfg.observations, env).compute(update_history=True)
    assert obs["policy"].shape == (4, 5 * 71)
    for frame in (obs["policy"][:, -71:], obs["critic"]):
        torch.testing.assert_close(frame[:, -3:-1], torch.stack((~t.walk_requested, t.walk_requested), dim=1).float())
        torch.testing.assert_close(frame[:, -1], t.gait_amplitude)
        assert not frame[0, -7:-3].any()
        torch.testing.assert_close(frame[1:, -5], t.gait_frequency[1:])
        torch.testing.assert_close(frame[1:, -4], t.gait_duty[1:])
    assert t.gait_frequency[0] > 0


def test_mixed_batch_matches_endpoints_without_squaring_the_walk_ramp(batch):
    env, t = batch
    drive = S10Stage1DriveV26EnvCfg().rewards
    walk = S10Stage1WalkV28EnvCfg().rewards
    rewards_v26.start_schedule(env, 1000, 24)
    actual = {k: score(env, env.cfg.rewards, k) for k in BLENDED + DRIVE + WALK}
    # Use the original single-mode formulas as independent references.
    t.cfg.walking = False
    rolling = {k: score(env, drive, k) for k in BLENDED + DRIVE}
    t.cfg.walking = True
    stepping = {k: score(env, walk, k) for k in BLENDED + WALK}
    # The V28 workspace already weights by the current amplitude. Obtain
    # its full-strength endpoint before constructing the expected blend.
    a = t.gait_amplitude.clone()
    t.gait_amplitude.fill_(1.0)
    stepping["turn_geometry"] = score(env, walk, "turn_geometry")
    t.gait_amplitude.copy_(a)
    for name in BLENDED:
        torch.testing.assert_close(actual[name], torch.lerp(rolling[name], stepping[name], a))
        assert not torch.allclose(rolling[name], stepping[name])
    for name in DRIVE:
        torch.testing.assert_close(actual[name], rolling[name] * (1.0 - a))
        assert actual[name][0] != 0 and actual[name][-1] == 0
    for name in WALK:
        torch.testing.assert_close(actual[name], stepping[name])
        assert actual[name][0] == 0 and actual[name][1:].abs().max() > 0


def test_stopping_last_swing_holding_and_recovery_match_v28(batch):
    env, t = batch
    t.stop.fill_(True)
    t.vel_command_b.zero_()
    t.gait.amplitude[:] = torch.tensor([0.5, 0.0, 0.0, 0.0])
    t.controller.state[:] = torch.tensor([1, 2, 2, 3])
    t.full_hold.active[2] = True
    t._settle_age.fill_(0.25)
    walk = S10Stage1WalkV28EnvCfg().rewards
    for name in BLENDED + WALK:
        torch.testing.assert_close(score(env, env.cfg.rewards, name), score(env, walk, name))
    for name in DRIVE:
        assert not score(env, env.cfg.rewards, name).any()
    assert score(env, env.cfg.rewards, "posture")[2] == 0
    assert not score(env, env.cfg.rewards, "turn_geometry")[[0, 3]].any()
