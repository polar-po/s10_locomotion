"""Stage2 V1 CPU checks using synthetic tensors and checkpoint metadata only."""

from types import SimpleNamespace

import pytest
import torch

from s10_locomotion import baseline_runner as runner
from s10_locomotion.holding_ppo import Stage2ModeStats
from s10_locomotion.sensor_symmetry import SensorMirrorLoss, SensorReflection
from s10_locomotion.stop_smoothness import StopSmoothness
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v28 import S10Stage1WalkV28EnvCfg

pytestmark = pytest.mark.unit


def config():
    from s10_locomotion.tasks.locomotion.config.s10.stage2.env_cfg_v1 import S10Stage2V1EnvCfg

    cfg = S10Stage2V1EnvCfg()
    cfg.balanced_training = True
    cfg.deceleration_noise_scale = 0.05
    cfg.validate()
    return cfg


def test_sensor_layout_and_smoothing():
    cfg = config()
    reflection = SensorReflection(cfg, "cpu")
    assert reflection.frame_size == 71
    history = torch.arange(2 * 5 * 71, dtype=torch.float32).view(2, -1)
    reflected = reflection.policy(history)
    torch.testing.assert_close(reflection.policy(reflected), history)
    tail = history.view(2, 5, 71)[:, :, 64:]
    torch.testing.assert_close(reflected.view(2, 5, 71)[:, :, 64:], tail * torch.tensor([-1, -1, 1, 1, 1, 1, 1]))
    noise = StopSmoothness(cfg, "cpu").perturb(torch.zeros(4, 355)).view(4, 5, 71)
    assert not noise[:, :, 6:9].any() and not noise[:, :, 41:].any()
    assert noise[:, :, :6].any() and noise[:, :, 9:41].any()
    assert SensorReflection(S10Stage1WalkV28EnvCfg(), "cpu").frame_size == 68
    cfg.observations.policy.gait_amplitude = None
    with pytest.raises(ValueError, match="observation"):
        SensorReflection(cfg, "cpu")


def test_turn_weight_tracks_gait_in_both_directions():
    mirror = SensorMirrorLoss(config(), "cpu")
    policy = torch.zeros(7, 5, 71)
    policy[:, -1, 8] = torch.tensor([1, -1, 1, 1, 0, 1, -1])
    policy[:, -1, 68:70] = torch.tensor([[1, 0], [0, 1], [0, 1], [1, 0], [1, 0], [1, 0], [1, 0]])
    policy[:, -1, 70] = torch.tensor([0, 1, 0.25, 0.75, 0, 0, 0])
    obs = {
        "policy": policy.flatten(1),
        runner.NOISE_SCALE_KEY: torch.ones(7, 16),
        runner.PHASE_KEY: torch.tensor([[0], [0], [0], [0], [0], [3], [2]]),
    }
    obs[runner.NOISE_SCALE_KEY][-1] = 0

    class ConstantOutput:
        output_distribution_params = (torch.zeros(7, 16),)

        def __call__(self, batch, stochastic_output):
            assert not stochastic_output
            return torch.ones(7, 16)

    result = mirror.compute_loss(ConstantOutput(), SimpleNamespace(observations=obs), 7)
    assert result.item() == pytest.approx((3 + 1 + 2.5 + 1.5 + 1 + 1 + 0) / 7)


def test_ownership_masks_before_action_sampling():
    command = SimpleNamespace(
        stop=torch.tensor([False, True, True, True, True]),
        controller=SimpleNamespace(state=torch.tensor([1, 1, 2, 2, 3]), MOVING=0, HOLDING=2),
        full_hold=SimpleNamespace(active=torch.tensor([False, False, False, True, False])),
    )
    alg = SimpleNamespace(
        command=command,
        device="cpu",
        noise_slices=[slice(0, 12), slice(12, 16)],
        mask_wheels=True,
        storage=SimpleNamespace(actions=torch.zeros(1, 5, 16)),
    )
    obs = {"policy": torch.zeros(5, 355)}
    batch = runner.PreparedStopPPO.rollout_observations(alg, obs)
    active = batch[runner.NOISE_SCALE_KEY] > 0
    assert active.sum(1).tolist() == [16, 16, 12, 0, 16]
    assert active[2, :12].all() and not active[2, 12:].any()
    assert batch[runner.PHASE_KEY].flatten().tolist() == [0, 1, 2, 2, 3]
    assert runner.NOISE_SCALE_KEY not in obs
    # Check the exact likelihood, entropy and KL reductions with synthetic
    # Gaussian parameters. Changing an inactive dimension must have no effect.
    zeros = torch.zeros_like(active, dtype=torch.float32)
    ones = torch.ones_like(zeros)
    normal = torch.distributions.Normal(zeros, ones)
    masked = SimpleNamespace(_inactive=~active, phase_stats=None, distribution=SimpleNamespace(_distribution=normal))
    masked._active_sum = lambda value: runner.PhaseScaledActor._active_sum(masked, value)
    kl = runner.PhaseScaledActor.get_kl_divergence(masked, (zeros, ones), ((~active).float() * 50, ones))
    assert not kl.any()
    logp = runner.PhaseScaledActor.get_output_log_prob(masked, (~active).float() * 50)
    torch.testing.assert_close(logp, active.sum(1) * normal.log_prob(zeros)[0, 0])
    entropy = runner.PhaseScaledActor.output_entropy.fget(masked)
    torch.testing.assert_close(entropy, active.sum(1) * normal.entropy()[0, 0])


def test_mode_stats_keep_original_indices_and_count_each_sample_once():
    policy = torch.zeros(7, 355)
    policy[:, -3:-1] = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [1, 0], [0, 1]])
    # Rows 2 and 5 are Full Holding. Row 3 is scripted preparation.
    actor_rows = torch.tensor([0, 1, 4, 6])
    critic_rows = torch.tensor([0, 1, 2, 4, 5, 6])
    stats = Stage2ModeStats(policy, actor_rows, critic_rows, torch.tensor([-1.0, 9.0, 3.0, -3.0]))
    for _ in range(2):
        for rows in (torch.tensor([4, 1]), torch.tensor([6, 0])):
            stats.actor(rows, rows.float(), rows.float() * -2)
        for rows in (torch.tensor([5, 0, 2]), torch.tensor([1, 4, 6])):
            stats.critic(rows, rows.float()[:, None] + 1)
    out = {}
    stats.write(out, False)
    for key, drive, walk in (
        ("actor_rows", 2, 2),
        ("critic_rows", 4, 2),
        ("full_rows", 2, 0),
        ("advantage_mean", 1, 3),
        ("advantage_std", 2, 6),
        ("kl", 2, 3.5),
        ("entropy", -4, -7),
        ("critic_mse", 3.75, 4.5),
    ):
        assert out[f"Stage2/PPO/Drive/{key}"] == drive
        assert out[f"Stage2/PPO/Walk/{key}"] == walk
    empty = torch.empty(0, dtype=torch.long)
    stats = Stage2ModeStats(policy, empty, critic_rows, torch.empty(0))
    out = {}
    stats.write(out, False)
    assert out["Stage2/PPO/Drive/full_rows"] == 4
    assert "Stage2/PPO/Drive/kl" not in out and "Stage2/PPO/Walk/advantage_mean" not in out


@pytest.mark.parametrize("iteration, progress", [(499, 0.0), (500, 0.0), (1000, 0.5), (1500, 1.0), (3000, 1.0)])
def test_walk_schedule_and_switching_share_absolute_iteration(iteration, progress):
    from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v26 import schedule_scale, start_schedule
    from s10_locomotion.tasks.locomotion.config.s10.stage2.curriculum import schedule

    env = SimpleNamespace(cfg=config(), common_step_counter=37)
    start_schedule(env, iteration - 1, 24)
    env.common_step_counter += 25
    assert schedule(env) == (progress, iteration >= 3000)
    for term in (env.cfg.rewards.turn_geometry, env.cfg.rewards.contact_motion, env.cfg.rewards.passive_wheel):
        assert schedule_scale(env, term.params["ramp"]) == 0.5 + 0.5 * progress


def test_checkpoint_separates_stage1_and_restores_both_terrain_levels(monkeypatch):
    cfg = config()
    stage1 = S10Stage1WalkV28EnvCfg()
    current = runner.control_contract(cfg)
    assert current["stage2_revision"] == 1 and current["mode_order"] == ("Drive", "Walk")
    assert current["mode_limits"] == {"Drive": (1.5, 0.0, 1.0), "Walk": (1.0, 0.25, 0.8)}
    for terms in current["observation_order"].values():
        assert terms[-2:] == ("locomotion_mode", "gait_amplitude")
    with pytest.raises(ValueError, match="contract differs"):
        runner.prepare_playback_contract(stage1, current)
    with pytest.raises(ValueError, match="contract differs"):
        runner.prepare_playback_contract(cfg, runner.control_contract(stage1))

    terrain = SimpleNamespace(
        cfg=cfg.scene.terrain,
        terrain_levels=torch.tensor([0, 1]),
        terrain_types=torch.tensor([0, 1]),
        terrain_origins=torch.zeros(2, 2, 3),
        env_origins=torch.zeros(2, 3),
    )
    command = SimpleNamespace(mode_levels=torch.tensor([[0, 1], [1, 0]]))
    env = SimpleNamespace(
        cfg=cfg,
        scene=SimpleNamespace(terrain=terrain, env_origins=torch.zeros(2, 3)),
        command_manager=SimpleNamespace(get_term=lambda _: command),
        device="cpu",
        episode_length_buf=torch.zeros(2, dtype=torch.long),
    )
    resumed = object.__new__(runner.SensorHistoryRunner)
    resets = []
    resumed.env = SimpleNamespace(unwrapped=env, reset=lambda: resets.append(command.mode_levels.clone()))
    resumed.alg = SimpleNamespace(learning_rate=0.001)
    resumed.current_learning_iteration = 1499
    infos = {}
    monkeypatch.setattr(runner.OnPolicyRunner, "save", lambda self, path, data: infos.update(data))
    monkeypatch.setattr(runner.OnPolicyRunner, "load", lambda *a, **kw: None)
    monkeypatch.setattr(runner.torch, "load", lambda *a, **kw: {"infos": infos, "iter": 1499})
    resumed.save("synthetic.pt")
    assert infos["s10_stage2_v1_profile"]["mode_schedule"] == (500, 1500, 3000)
    assert "s10_v28_training_mix" not in infos
    saved = infos["s10_distance_curriculum"]
    command.mode_levels.zero_()
    resumed.load("synthetic.pt")
    assert resets[0].tolist() == [[0, 1], [1, 0]] and resumed.current_learning_iteration == 1500
    original = saved.pop("mode_levels")
    for levels in (None, original[:, 0], original.float(), original - 1, original + 100):
        if levels is not None:
            saved["mode_levels"] = levels
        with pytest.raises(ValueError, match="terrain levels"):
            resumed.load("synthetic.pt")
    saved["mode_levels"] = original
    profile = infos.pop("s10_stage2_v1_profile")
    with pytest.raises(ValueError, match="training profile"):
        resumed.load("synthetic.pt")
    infos["s10_stage2_v1_profile"] = profile
    cfg.mode_schedule = (500, 1500, 3001)
    with pytest.raises(ValueError, match="training mix"):
        resumed.load("synthetic.pt")
    assert len(resets) == 1
