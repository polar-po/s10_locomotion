"""Vanilla PPO runner with an explicit sensor-controller checkpoint contract."""

import hashlib
import json
from copy import copy, deepcopy
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner
from torch.distributions import Normal

V19_DECELERATION_SCALE = 0.05
V19_TRANSFER_LR = 1e-5
NOISE_SCALE_KEY = "s10_action_std_scale"
PHASE_KEY = "s10_control_phase"
PHASES = ("Moving", "Deceleration", "Holding", "Recovery")


class PhaseScaledActor(MLPModel):
    """Apply the stored rollout scale to PPO's Gaussian without changing the mean network."""

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        mean = super().forward(obs, masks=masks, hidden_state=hidden_state, stochastic_output=False)
        if not stochastic_output:
            return mean
        self.distribution.update(mean)
        # Plain stochastic playback (e.g. an isolated diagnostic) supplies no rollout metadata.
        if NOISE_SCALE_KEY not in obs:
            self._inactive = torch.zeros_like(mean, dtype=torch.bool)
            return self.distribution.sample()
        scale = obs[NOISE_SCALE_KEY]
        self._phase = obs[PHASE_KEY].flatten()
        # Zero is an ownership sentinel, never the standard deviation of a Gaussian.
        self._inactive = scale == 0
        std = (self.distribution.std * scale).masked_fill(self._inactive, 1.0)
        self.distribution._distribution = Normal(mean.masked_fill(self._inactive, 0.0), std)
        return self.distribution.sample().masked_fill(self._inactive, 0.0)

    def _active_sum(self, values):
        return values.masked_fill(self._inactive, 0.0).sum(-1)

    def get_output_log_prob(self, outputs):
        return self._active_sum(self.distribution._distribution.log_prob(outputs))

    @property
    def output_entropy(self):
        return self._active_sum(self.distribution._distribution.entropy())

    def get_kl_divergence(self, old_params, new_params):
        components = torch.distributions.kl_divergence(Normal(*old_params), Normal(*new_params))
        kl = self._active_sum(components)
        if self.phase_stats is not None:
            with torch.no_grad():
                # Same minibatch and pre-step KL used by adaptive PPO. No extra network pass.
                legs, wheels = self.action_slices
                if getattr(self, "axis_kl", None) is not None:
                    active = components.masked_fill(self._inactive, 0)
                    by_group = torch.stack((active[:, legs].sum(1), active[:, wheels].sum(1)), 1)
                    self.axis_kl.index_add_(0, self._phase.long(), by_group)
                std = old_params[1].masked_fill(self._inactive, 0.0)
                rows = torch.stack((torch.ones_like(kl), kl, std[:, legs].mean(1), std[:, wheels].mean(1)), 1)
                self.phase_stats.index_add_(0, self._phase.long(), rows)
        return kl


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _revision_name(cfg):
    revision = getattr(cfg, "stage2_revision", None)
    return f"Stage2V{revision}" if revision is not None else f"V{cfg.stage1_revision}"


def _unified(cfg):
    return getattr(cfg, "stage2_revision", None) in (1, 3)


def control_contract(cfg):
    stage2 = getattr(cfg, "stage2_revision", None)
    if stage2 is not None:
        if stage2 == 3:
            from .tasks.locomotion.config.s10.stage2.env_cfg_v3 import S10Stage2V3EnvCfg as expected
        else:
            from .tasks.locomotion.config.s10.stage2.env_cfg_v1 import S10Stage2V1EnvCfg as expected

        if not _unified(cfg) or cfg.stage1_revision != 28 or not isinstance(cfg, expected):
            raise ValueError("Select the matching Stage2 Unified task without revision overrides.")
    elif cfg.stage1_revision == 28:
        from .tasks.locomotion.config.s10.stage1.env_cfg_v28 import S10Stage1WalkV28EnvCfg

        if not isinstance(cfg, S10Stage1WalkV28EnvCfg):
            raise ValueError("V28 requires Research-S10-Stage1V28-Walk. Do not override env.stage1_revision.")
    cfg.validate_control_contract()
    model = Path(cfg.scene.robot.spawn.usd_path)
    if not model.is_file():
        raise FileNotFoundError(f"Stage1 model must be prepared before training: {model}")
    command = cfg.commands.base_velocity.to_dict()
    # Keyboard/fixed-command playback changes the source, never the controller.
    command.pop("class_type")
    command.pop("debug_vis")
    for name in ("fixed_cases", "keyboard_raw", "keyboard_untrained"):
        command.pop(name, None)
    observations = {}
    for name in ("policy", "critic"):
        group = getattr(cfg.observations, name).to_dict()
        # Disabling sensor noise at evaluation does not change the policy layout.
        group.pop("enable_corruption", None)
        observations[name] = group
    contract = {
        "schema": "s10_sensor_control_1",
        "revision": cfg.stage1_revision,
        "walking": cfg.commands.base_velocity.walking,
        "variant": cfg.controller_variant,
        "physics_dt": cfg.sim.dt,
        "decimation": cfg.decimation,
        "physics": cfg.sim.physics.to_dict(),
        "spawn_articulation": [value.to_dict() for value in cfg.scene.robot.spawn.articulation_props],
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "actuators": cfg.scene.robot.to_dict()["actuators"],
        "nominal_joint_positions": cfg.scene.robot.init_state.joint_pos,
        "command": command,
        "actions": cfg.actions.to_dict(),
        "observations": observations,
        "rewards": cfg.rewards.to_dict(),
    }
    if cfg.stage1_revision in (19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
        from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import applied_last_action

        if cfg.observations.policy.actions.func is applied_last_action:
            contract["holding_wheel_feedback"] = "applied_v1"
    if cfg.stage1_revision in (21, 22, 23, 24, 25, 26, 27, 28):
        contract["full_hold"] = dict(cfg.full_hold)
    if cfg.stage1_revision in (22, 23, 24, 25, 26, 27, 28):
        contract["leg_handover"] = "filtered_joint_release_v1"
    if cfg.stage1_revision in (23, 24, 25, 26, 27, 28):
        contract["leg_handover"] = "load_window_v1"
        contract["wheel_handover"] = "windowed_yaw_quintic_v1"
    if cfg.stage1_revision in (25, 26, 27, 28):
        contract["holding_rate_tau_s"] = cfg.holding_rate_tau_s
    if cfg.stage1_revision in (26, 27, 28) and cfg.commands.base_velocity.walking:
        if cfg.walk_entry_window:
            contract["wheel_first_entry"] = "xy_yaw_window_v1"
        # Preserve the exact original V26 checkpoint contract at unit scale.
        tracking = contract["rewards"]["track_lin_vel_xy_exp"]["params"]
        if tracking.get("lateral_error_scale") == 1.0:
            del tracking["lateral_error_scale"]
    if cfg.stage1_revision == 28:
        contract["fixed_leg_kd"] = cfg.fixed_leg_kd
    if stage2 is not None:
        from .tasks.locomotion.config.s10.stage2.mode_transition import DRIVE_LIMITS, WALK_LIMITS

        # Command ranges describe the union. The per-mode limits and term order
        # also affect deployment and would otherwise be lost in the sorted digest.
        contract.update(
            schema="s10_stage2_sensor_control_1",
            stage2_revision=stage2,
            mode_order=("Drive", "Walk"),
            mode_limits={"Drive": DRIVE_LIMITS, "Walk": WALK_LIMITS},
            observation_order={
                name: tuple(key for key, term in vars(getattr(cfg.observations, name)).items() if hasattr(term, "func"))
                for name in observations
            },
        )
        if stage2 == 3:
            from .command_shape import ACCEL_SAMPLES

            # V1 and V3 have the same input width, but different ownership and state encoding.
            contract.update(
                schema="s10_stage2_sensor_control_3",
                leg_handover="actor_through_stable_holding",
                holding_order=("Actor", "WheelHolding", "StableHolding"),
                command_profile=cfg.command_profile,
                acceleration_samples=ACCEL_SAMPLES,
            )
    return contract


def prepare_playback_contract(cfg, saved):
    """Restore supported playback settings, then verify the complete checkpoint contract."""
    if (
        cfg.stage1_revision == 19
        and isinstance(saved, dict)
        and saved.get("revision") == 19
        and "holding_wheel_feedback" not in saved
    ):
        cfg.use_legacy_feedback()
    if (
        cfg.stage1_revision in (25, 26, 27, 28)
        and isinstance(saved, dict)
        and saved.get("revision") == cfg.stage1_revision
        and saved.get("stage2_revision") == getattr(cfg, "stage2_revision", None)
    ):
        cfg.holding_rate_tau_s = float(saved.get("holding_rate_tau_s", 0.0))
        if cfg.stage1_revision == 26 and cfg.commands.base_velocity.walking and saved.get("walking") is True:
            cfg.walk_entry_window = saved.get("wheel_first_entry") == "xy_yaw_window_v1"
            params = saved.get("rewards", {}).get("track_lin_vel_xy_exp", {}).get("params", {})
            scale = float(params.get("lateral_error_scale", 1.0))
            cfg.rewards.track_lin_vel_xy_exp.params["lateral_error_scale"] = scale
        if cfg.stage1_revision == 26 and not cfg.commands.base_velocity.walking and saved.get("walking") is False:
            # Play and evaluation reconstruct only the optional forward-turn comparison.
            # Training resume still requires an exact match to the requested configuration.
            geometry = saved.get("rewards", {}).get("turn_geometry", {}).get("params", {})
            cfg.rewards.turn_geometry.params["forward_relief_m"] = float(geometry.get("forward_relief_m", 0.0))
        cfg.validate_control_contract()
    validate_contract(cfg, saved)


def validate_contract(cfg, saved):
    actual = control_contract(cfg)
    # V17 checkpoints predating the selector used the original transition rule.
    # They remain playable only with an explicitly matching original environment.
    if isinstance(saved, dict) and isinstance(saved.get("command"), dict) and "transition_rule" not in saved["command"]:
        saved = {**saved, "command": {**saved["command"], "transition_rule": "original"}}
    if not isinstance(saved, dict) or digest(saved) != digest(actual):
        raise ValueError(
            f"{_revision_name(cfg)} checkpoint contract differs: "
            "Task/controller/transition rule/history/model/reward/physics. "
            "Start a fresh run for a different controller variant."
        )


def training_profile(cfg):
    if not getattr(cfg, "balanced_training", False):
        return None
    profile = {
        key: getattr(cfg, key)
        for key in (
            "scenario_fractions",
            "recovery_push_fractions",
            "leg_noise_scales",
            "deceleration_noise_scale",
            "recovery_noise_taper",
            "stop_surface_min_travel_m",
            "stop_spawn_plateau_width_m",
        )
    }
    if cfg.stage1_revision in (20, 21, 22, 23, 24, 25, 26, 27, 28):
        profile["mirror_loss_coeff"] = cfg.mirror_loss_coeff
    if cfg.stage1_revision in (21, 22, 23, 24, 25, 26, 27, 28):
        profile["settling_training"] = dict(cfg.settling_training)
    if cfg.stage1_revision in (22, 23, 24, 25, 26, 27, 28):
        profile["stop_noise_mix"] = dict(cfg.stop_noise_mix)
    if cfg.stage1_revision in (23, 24, 25, 26, 27, 28):
        profile["turn_mirror_factor"] = cfg.turn_mirror_factor
    if cfg.stage1_revision in (24, 25, 26, 27, 28):
        profile["stop_smoothness"] = dict(cfg.stop_smoothness)
    if _unified(cfg):
        profile.update(mode_fractions=tuple(cfg.mode_fractions), mode_schedule=tuple(cfg.mode_schedule))
        if cfg.stage2_revision == 3:
            profile["command_profile"] = cfg.command_profile
    return profile


def _profile_prefix(cfg):
    if _unified(cfg):
        return f"s10_stage2_v{cfg.stage2_revision}"
    return f"s10_v{cfg.stage1_revision}"


def restore_v19_profile(cfg, infos):
    """Reconstruct a recorded mix on a diagnostic config, never on a playback map."""
    prefix = _profile_prefix(cfg)
    saved = infos.get(prefix + "_training_mix")
    if saved is None:
        return
    cfg.balanced_training = True
    profile = infos.get(prefix + "_profile")
    if profile is not None:
        if profile.keys() != training_profile(cfg).keys() or digest(profile) != saved:
            raise ValueError(f"Invalid V{cfg.stage1_revision} training profile.")
        for key, value in profile.items():
            setattr(cfg, key, value)
        return
    if cfg.stage1_revision in (20, 21, 22, 23, 24, 25, 26, 27, 28):
        raise ValueError(f"Missing V{cfg.stage1_revision} training profile.")
    # Pre-mask checkpoints stored only a hash. Resolve known recipes, never guess.
    recipe = {
        "scenarios": cfg.scenario_fractions,
        "disturbances": cfg.recovery_push_fractions,
        "leg_noise": cfg.leg_noise_scales,
        "stop_travel": cfg.stop_surface_min_travel_m,
    }
    cfg.recovery_noise_taper = False
    if digest(recipe) == saved:
        cfg.deceleration_noise_scale = None
    elif digest({**recipe, "deceleration_noise": V19_DECELERATION_SCALE}) == saved:
        cfg.deceleration_noise_scale = V19_DECELERATION_SCALE
    else:
        raise ValueError("Unknown legacy V19 training mix. Cannot infer sampled noise.")


class PreparedStopPPO(PPO):
    """Use upstream PPO on the actor-controlled part of a feed-forward rollout."""

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        command = env.unwrapped.command_manager.get_term("base_velocity")
        noise_slices = []
        if command.stop_training:
            manager = env.unwrapped.action_manager
            for name in ("joint_pos", "wheel"):
                term = manager.active_terms.index(name)
                offset = sum(manager.action_term_dim[:term])
                noise_slices.append(slice(offset, offset + manager.action_term_dim[term]))
            obs = obs.copy()
            obs[NOISE_SCALE_KEY] = torch.ones((env.num_envs, env.num_actions), device=obs.device or device)
            obs[PHASE_KEY] = torch.zeros((env.num_envs, 1), device=obs.device or device, dtype=torch.long)
            cfg["actor"] = {**cfg["actor"], "class_name": "s10_locomotion.baseline_runner:PhaseScaledActor"}
        mirror = env.unwrapped.cfg.stage1_revision in (20, 21, 22, 23, 24, 25, 26, 27, 28)
        if mirror and cfg["algorithm"].get("symmetry_cfg") is not None:
            raise ValueError("S10 uses an actor-only mirror loss. Leave PPO symmetry_cfg unset.")
        smoother = None
        if (
            noise_slices
            and env.unwrapped.cfg.stage1_revision in (24, 25, 26, 27, 28)
            and env.unwrapped.cfg.stop_smoothness["coefficient"]
        ):
            from .stop_smoothness import WEIGHT_KEY, StopSmoothness

            smoother = StopSmoothness(env.unwrapped.cfg, device)
            obs[WEIGHT_KEY] = torch.zeros((env.num_envs, 1), device=obs.device or device)
        algorithm = PPO.construct_algorithm(obs, env, cfg, device)
        algorithm.smoother = smoother
        algorithm.record_v24 = env.unwrapped.cfg.stage1_revision in (24, 25, 26, 27, 28)
        algorithm.command = command
        algorithm.stage2 = _unified(env.unwrapped.cfg)
        algorithm.stable_holding = getattr(env.unwrapped.cfg, "stage2_revision", None) == 3
        algorithm.noise_slices = noise_slices
        algorithm.update_stats = {}
        algorithm.sensor_mirror = None
        if noise_slices:
            from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import applied_last_action

            algorithm.mask_wheels = env.unwrapped.cfg.observations.policy.actions.func is applied_last_action
            if algorithm.stage2:
                from s10_locomotion.sensor_symmetry import HISTORY, STAGE2_FRAME_SIZE

                if (
                    noise_slices != [slice(0, 12), slice(12, 16)]
                    or env.num_actions != 16
                    or not algorithm.mask_wheels
                    or not hasattr(command, "full_hold")
                    or getattr(command.full_hold, "active_legs", False) != algorithm.stable_holding
                    or obs["policy"].shape[-1] != HISTORY * STAGE2_FRAME_SIZE
                    or list(algorithm._raw_actor.obs_groups) != ["policy"]
                ):
                    raise ValueError("Stage2 requires a 71x5 sensor policy and 12 leg + 4 wheel ownership masks.")
            if mirror and env.unwrapped.cfg.mirror_loss_coeff:
                from s10_locomotion.sensor_symmetry import HISTORY, SensorMirrorLoss

                reflection_loss = SensorMirrorLoss(env.unwrapped.cfg, device)

                if (
                    noise_slices != [slice(0, 12), slice(12, 16)]
                    or not algorithm.mask_wheels
                    or obs["policy"].shape[-1] != reflection_loss.reflection.frame_size * HISTORY
                    or list(algorithm._raw_actor.obs_groups) != ["policy"]
                ):
                    raise ValueError("S10 mirror loss requires the S10 sensor layout and applied wheel feedback.")
                algorithm.sensor_mirror = reflection_loss
                algorithm.symmetry = algorithm.sensor_mirror
            algorithm._raw_actor.action_slices = noise_slices
            algorithm._raw_actor.phase_stats = None
            algorithm._step_rates = []
            algorithm.optimizer.register_step_pre_hook(algorithm._record_step_rate)
        algorithm.learnable = torch.ones_like(algorithm.storage.dones[..., 0], dtype=torch.bool)
        if algorithm.actor.is_recurrent or algorithm.critic.is_recurrent:
            raise ValueError("Prepared stop rollouts require the feed-forward sensor-history policy.")
        return algorithm

    def rollout_observations(self, obs):
        if self.noise_slices:
            obs = obs.copy()
            command = self.command
            c = command.controller
            phase = torch.where(command.stop, c.state, c.MOVING).to(self.device)
            scale = self.storage.actions.new_ones(self.storage.actions.shape[1:])
            if hasattr(command, "action_noise_scales"):
                factors = command.action_noise_scales().to(self.device)
                for columns, factor in zip(self.noise_slices, factors.unbind(0), strict=True):
                    scale[:, columns] = factor[:, None]
            if self.mask_wheels:
                scale[:, self.noise_slices[1]].masked_fill_((phase == c.HOLDING)[:, None], 0.0)
            if hasattr(command, "full_hold") and not getattr(command.full_hold, "active_legs", False):
                scale.masked_fill_(command.full_hold.active.to(self.device)[:, None], 0.0)
            obs[NOISE_SCALE_KEY] = scale
            obs[PHASE_KEY] = phase[:, None]
            if getattr(self, "smoother", None) is not None:
                from .stop_smoothness import WEIGHT_KEY, settling_weight

                obs[WEIGHT_KEY] = settling_weight(command, self.smoother.p).to(self.device)[:, None]
        return obs

    def act(self, obs):
        actions = super().act(self.rollout_observations(obs))
        if hasattr(self.command, "full_hold"):
            self.command.full_hold.policy_mean = self.transition.distribution_params[0][:, :12].to(self.command.device)
        preparing = getattr(self.command, "preparing", None)
        if preparing is None:
            self.learnable[self.storage.step].fill_(True)
            return actions
        preparing = preparing.to(actions.device)
        self.learnable[self.storage.step].copy_(~preparing)
        # Zero residual applies nominal leg PD and the ordinary delayed wheel reference.
        return actions.masked_fill(preparing[:, None], 0.0)

    def process_env_step(self, obs, rewards, dones, extras):
        learnable = self.learnable[self.storage.step]
        # Preparation is a prefix of a new episode. It must not connect return
        # traces to the previous episode or bootstrap across scripted steps.
        super().process_env_step(obs, rewards, dones | ~learnable, extras)

    def _actor_rollout(self, indices):
        original = self.storage
        rollout = copy(original)
        rollout.num_envs = len(indices)
        rollout.num_transitions_per_env = 1
        for name in ("observations", "actions", "values", "returns", "actions_log_prob"):
            buffer = getattr(original, name)
            setattr(rollout, name, buffer.flatten(0, 1)[indices].unsqueeze(0))
        rollout.distribution_params = tuple(p.flatten(0, 1)[indices].unsqueeze(0) for p in original.distribution_params)
        advantages = rollout.returns - rollout.values
        if not self.normalize_advantage_per_mini_batch:
            correction = 1 if len(indices) > 1 else 0
            advantages = (advantages - advantages.mean()) / (advantages.std(correction=correction) + 1e-8)
        rollout.advantages = advantages
        return rollout

    def _record_step_rate(self, optimizer, args, kwargs):
        self._step_rates.append(float(optimizer.param_groups[0]["lr"]))

    def update(self):
        self.update_stats = {}
        if not self.noise_slices:
            return self._update_learnable()
        self._step_rates.clear()
        if self.sensor_mirror is not None:
            self.sensor_mirror.stats.zero_()
        if getattr(self, "smoother", None) is not None:
            self.smoother.stats.zero_()
        actor = self._raw_actor
        if getattr(self, "record_v24", False):
            from .stop_smoothness import record_mean_changes

            record_mean_changes(self)
            actor.axis_kl = self.storage.actions.new_zeros((len(PHASES), 2))
        actor.phase_stats = self.storage.actions.new_zeros((len(PHASES), 4))
        try:
            losses = self._update_learnable()
            if self.sensor_mirror is not None:
                self.sensor_mirror.write_stats(self.update_stats, self.is_multi_gpu)
            if getattr(self, "smoother", None) is not None:
                self.smoother.write_stats(self.update_stats, self.is_multi_gpu)
            totals = actor.phase_stats
            axis_kl = getattr(actor, "axis_kl", None)
            if axis_kl is not None and self.is_multi_gpu:
                torch.distributed.all_reduce(axis_kl)
            if self.is_multi_gpu:
                torch.distributed.all_reduce(totals)
            active_sum = active_dims = 0.0
            leg_dim, wheel_dim = (s.stop - s.start for s in self.noise_slices)
            for name, (count, kl, legs, wheels) in zip(PHASES, totals.tolist(), strict=True):
                if count:
                    active_sum += legs * leg_dim + wheels * wheel_dim
                    active_dims += count * (leg_dim if name == "Holding" and self.mask_wheels else leg_dim + wheel_dim)
                    self.update_stats[f"{name}/kl"] = kl / count
                    if axis_kl is not None:
                        leg_total, wheel_total = axis_kl[PHASES.index(name)].tolist()
                        self.update_stats[f"{name}/leg_kl"] = leg_total / (count * leg_dim)
                        if name != "Holding":
                            self.update_stats[f"{name}/wheel_kl"] = wheel_total / (count * wheel_dim)
                    self.update_stats[f"{name}/leg_std"] = legs / count
                    self.update_stats[f"{name}/wheel_std"] = wheels / count
            if active_dims:
                self.update_stats["active_std"] = active_sum / active_dims
            rates = self._step_rates
            if rates:
                self.update_stats.update(lr_first=rates[0], lr_min=min(rates), lr_max=max(rates), lr_last=rates[-1])
            return losses
        finally:
            actor.phase_stats = None
            actor.axis_kl = None

    def _update_learnable(self):
        if hasattr(self.command, "full_hold"):
            from .holding_ppo import update_holding

            return update_holding(self)
        indices = self.learnable.flatten().nonzero().flatten()
        batches = min(self.num_mini_batches, len(indices))
        if self.is_multi_gpu:
            shared = torch.tensor(batches, device=self.device)
            torch.distributed.all_reduce(shared, op=torch.distributed.ReduceOp.MIN)
            batches = int(shared.item())
        if not batches:
            self.storage.clear()
            return {"value": 0.0, "surrogate": 0.0, "entropy": 0.0, "update_skipped": 1.0}
        if len(indices) == self.learnable.numel() and batches == self.num_mini_batches:
            return super().update()

        # Keep GAE on the original time axis. The compacted view also excludes
        # scripted observations from KL, entropy, critic loss and normalization.
        storage, num_batches = self.storage, self.num_mini_batches
        self.storage = self._actor_rollout(indices)
        self.num_mini_batches = batches
        try:
            result = super().update()
        finally:
            self.storage, self.num_mini_batches = storage, num_batches
        self.storage.clear()
        return result


class SensorHistoryRunner(OnPolicyRunner):
    """Extend checkpoint contracts and passive logging; keep upstream PPO intact."""

    playback_only = False

    def __init__(self, *args, **kwargs):
        from s10_locomotion.sensor_metrics import SensorMetricsLogger

        super().__init__(*args, **kwargs)
        diagnostics = self.env.unwrapped.command_manager.get_term("base_velocity").diagnostics
        self.logger = SensorMetricsLogger(self.logger, diagnostics)
        if isinstance(self.alg, PreparedStopPPO):
            self.logger.ppo = self.alg
            self.logger.coverage = getattr(self.alg.command, "coverage", None)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        from s10_locomotion.experiment_reports import training_report_session

        env = self.env.unwrapped
        balanced = getattr(env.cfg, "balanced_training", False)
        if _unified(env.cfg) and (
            not balanced or not isinstance(self.alg, PreparedStopPPO) or not self.alg.noise_slices
        ):
            raise ValueError("Stage2 training requires balanced stops and masked PPO actions.")
        if self.logger.log_dir is not None and not self.logger.disable_logs and not balanced:
            self.logger.metrics.write_schema(self.logger.log_dir)
        if isinstance(self.alg, PreparedStopPPO):
            print(
                f"[{_revision_name(env.cfg)}] start_iter={self.current_learning_iteration}, "
                f"additional={num_learning_iterations}, "
                f"optimizer_lr={self.alg.optimizer.param_groups[0]['lr']:.8g}, "
                f"balanced={balanced}, decel_scale={self.env.unwrapped.cfg.deceleration_noise_scale}, "
                f"recovery_taper={getattr(self.alg.command, '_taper', False)}"
                + (
                    f", mirror_loss_coeff={self.env.unwrapped.cfg.mirror_loss_coeff}"
                    if self.env.unwrapped.cfg.stage1_revision in (20, 21, 22, 23, 24, 25, 26, 27, 28)
                    else ""
                )
            )
        if env.cfg.stage1_revision in (26, 27, 28) and env.cfg.commands.base_velocity.walking:
            from .tasks.locomotion.config.s10.stage1.rewards_v26 import start_schedule

            start_schedule(env, self.current_learning_iteration, self.cfg["num_steps_per_env"])
        with training_report_session(self, num_learning_iterations):
            if balanced:
                self.env.unwrapped.episode_length_buf.zero_()
                self.env.reset()  # Include the first planned spawn in coverage.
            return super().learn(num_learning_iterations, init_at_random_ep_len=init_at_random_ep_len)

    def initialize_v19(self, path):
        """Continue learning from V19 weights with a fresh optimizer and iteration counter."""
        env = self.env.unwrapped
        if self.playback_only or env.cfg.stage1_revision != 19 or not env.cfg.balanced_training:
            raise ValueError("V19 warm-start requires the balanced training profile.")
        if getattr(self, "resume_info", None) or getattr(self, "actor_initialization", None):
            raise ValueError("V19 initialization must precede any loading or training.")
        if self.current_learning_iteration or self.alg.optimizer.state:
            raise ValueError("V19 initialization needs a fresh optimizer and iteration counter.")
        path = Path(path).expanduser().resolve(strict=True)
        saved = torch.load(path, weights_only=False, map_location="cpu")
        infos = saved.get("infos") or {}
        # Only this explicit transfer can cross the V19 feedback revision. Resume stays strict.
        prepare_playback_contract(deepcopy(env.cfg), infos.get("s10_control_contract"))
        self.alg.load(saved, {"actor": True, "critic": True}, strict=True)
        terrain = env.scene.terrain
        state = infos.get("s10_distance_curriculum", {})
        levels, types = state.get("levels"), state.get("types")
        if (
            not isinstance(levels, torch.Tensor)
            or not isinstance(types, torch.Tensor)
            or levels.ndim != 1
            or levels.shape != types.shape
            or levels.dtype != torch.long
            or types.dtype != torch.long
            or (levels < 0).any()
            or (levels >= terrain.cfg.terrain_generator.num_rows).any()
        ):
            raise ValueError("V19 warm-start requires the saved terrain curriculum levels.")
        current_types = terrain.terrain_types.cpu()
        restored = torch.empty_like(current_types)
        for column in current_types.unique().tolist():
            saved_levels = levels[types == column]
            ids = (current_types == column).nonzero().flatten()
            if not len(saved_levels):
                raise ValueError(f"The V19 source checkpoint has no environments in terrain column {column}.")
            restored[ids] = saved_levels[torch.arange(len(ids)) % len(saved_levels)]
        terrain.terrain_levels.copy_(restored.to(env.device))
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        env.scene.env_origins[:] = terrain.env_origins
        print(f"[V19] Warm start from {path} with a fresh optimizer, lr={self.alg.learning_rate:.8g}")
        self.actor_initialization = {
            "checkpoint": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source_iteration": int(saved["iter"]),
            "critic_restored": True,
            "initial_learning_rate": self.alg.learning_rate,
            "optimizer_restored": False,
            "terrain_levels_restored_by_column": True,
        }

    @staticmethod
    def training_mix(cfg):
        profile = training_profile(cfg)
        return digest(profile) if profile is not None else None

    def save(self, path, infos=None):
        env = self.env.unwrapped
        terrain = env.scene.terrain
        infos = dict(infos or {})
        infos["s10_control_contract"] = control_contract(env.cfg)
        if (recipe := self.training_mix(env.cfg)) is not None:
            prefix = _profile_prefix(env.cfg)
            infos[prefix + "_profile"] = training_profile(env.cfg)
            infos[prefix + "_training_mix"] = recipe
        if (smoother := getattr(self.alg, "smoother", None)) is not None and not self.alg.is_multi_gpu:
            infos["s10_settling_rng"] = smoother.rng.get_state()
        infos["s10_distance_curriculum"] = {
            "generator_sha256": digest(terrain.cfg.terrain_generator.to_dict()),
            "levels": terrain.terrain_levels.detach().cpu().clone(),
            "types": terrain.terrain_types.detach().cpu().clone(),
            "events_sha256": digest(env.cfg.events.to_dict()),
        }
        if _unified(env.cfg):
            command = env.command_manager.get_term("base_velocity")
            infos["s10_distance_curriculum"]["mode_levels"] = command.mode_levels.detach().cpu().clone()
        super().save(path, infos)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        saved = torch.load(path, weights_only=False, map_location="cpu")
        infos = saved.get("infos") or {}
        env = self.env.unwrapped
        if getattr(self, "actor_initialization", None):
            raise ValueError("Choose V19 checkpoint initialization or resume, never both.")
        contract = infos.get("s10_control_contract")
        if (
            not self.playback_only
            and env.cfg.stage1_revision == 19
            and isinstance(contract, dict)
            and contract.get("revision") == 19
            and "holding_wheel_feedback" not in contract
            and getattr(self.alg, "mask_wheels", False)
        ):
            raise ValueError(
                "V19 checkpoint contract differs in Holding feedback. "
                "Use agent.initial_v19_checkpoint=<path> instead of --checkpoint."
            )
        validate_contract(env.cfg, contract)
        if self.playback_only:
            selected = {"actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False}
            return super().load(path, selected, strict, map_location)
        prefix = _profile_prefix(env.cfg)
        saved_mix = infos.get(prefix + "_training_mix")
        if _unified(env.cfg) and digest(infos.get(prefix + "_profile")) != saved_mix:
            raise ValueError("Stage2 resume requires the recorded training profile and its matching digest.")
        if saved_mix != self.training_mix(env.cfg):
            if (
                env.cfg.stage1_revision != 19
                or not load_cfg
                or load_cfg.get("optimizer", True)
                or load_cfg.get("iteration", True)
            ):
                raise ValueError(f"{_revision_name(env.cfg)} resume requires the same training mix.")
            # A read-only prepared-hold trace may use a legacy recipe digest.
            restored = deepcopy(env.cfg)
            restore_v19_profile(restored, infos)
            if not infos.get("s10_v19_training_mix") or self.training_mix(restored) != self.training_mix(env.cfg):
                raise ValueError("V19 trace requires the saved training mix.")
        state = infos.get("s10_distance_curriculum", {})
        terrain = env.scene.terrain
        if state.get("generator_sha256") != digest(terrain.cfg.terrain_generator.to_dict()) or state.get(
            "events_sha256"
        ) != digest(env.cfg.events.to_dict()):
            raise ValueError(f"Terrain or domain randomization differs from the saved {_revision_name(env.cfg)} run.")
        levels, types = state.get("levels"), state.get("types")
        if (
            not isinstance(levels, torch.Tensor)
            or not isinstance(types, torch.Tensor)
            or levels.shape != terrain.terrain_levels.shape
            or types.shape != terrain.terrain_types.shape
            or levels.dtype != torch.long
            or types.dtype != torch.long
            or (levels < 0).any()
            or (levels >= terrain.cfg.terrain_generator.num_rows).any()
            or not torch.equal(types, terrain.terrain_types.cpu())
        ):
            raise ValueError("Resume requires matching environment count and valid terrain assignments.")
        mode_levels = None
        if _unified(env.cfg):
            mode_levels = state.get("mode_levels")
            if (
                not isinstance(mode_levels, torch.Tensor)
                or mode_levels.shape != (levels.numel(), 2)
                or mode_levels.dtype != terrain.terrain_levels.dtype
                or (mode_levels < 0).any()
                or (mode_levels >= terrain.cfg.terrain_generator.num_rows).any()
            ):
                raise ValueError("Stage2 resume requires valid per-environment Drive and Walk terrain levels.")
        result = super().load(path, load_cfg, strict, map_location)
        if (
            (smoother := getattr(self.alg, "smoother", None)) is not None
            and not self.alg.is_multi_gpu
            and "s10_settling_rng" in infos
            and (load_cfg is None or load_cfg.get("iteration", True))
        ):
            smoother.rng.set_state(infos["s10_settling_rng"])
        if env.cfg.stage1_revision in (19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
            self.resume_info = {
                "checkpoint": str(path),
                "source_iteration": int(saved["iter"]),
                "optimizer_restored": load_cfg is None or bool(load_cfg.get("optimizer")),
                "initial_learning_rate": self.alg.learning_rate,
            }
            print(f"[{_revision_name(env.cfg)}] Resume {self.resume_info}")
        if load_cfg is None or load_cfg.get("iteration", True):
            self.current_learning_iteration += 1  # saved iter is the last completed iteration
        terrain.terrain_levels.copy_(levels.to(env.device))
        if mode_levels is not None:
            env.command_manager.get_term("base_velocity").mode_levels.copy_(mode_levels)
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        env.scene.env_origins[:] = terrain.env_origins
        # New physical episodes: re-fill encoder/reference/history from new reset.
        env.episode_length_buf.zero_()
        self.env.reset()
        return result


class SensorHistoryPlaybackRunner(SensorHistoryRunner):
    playback_only = True
