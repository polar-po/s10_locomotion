"""Sagittal reflection for the S10 five-frame sensor policy."""

import torch

POLICY_TERMS = (
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos",
    "joint_vel",
    "actions",
    "wheel_mapping",
    "wheel_reference_error",
)
LEGS = ("fl", "fr", "hl", "hr")
LEG_JOINTS = [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hipx", "hipy", "knee")]
WHEEL_JOINTS = [f"{leg}_wheel_joint" for leg in LEGS]
HISTORY = 5
FRAME_SIZE = 63
STAGE2_FRAME_SIZE = 71
STAGE2_STABLE = 59  # Third holding one-hot channel in Stage2 V3 only.
STAGE2_MODE = slice(68, 70)
STAGE2_AMPLITUDE = 70


class SensorReflection:
    """Maps raw observations before normalization and actor means before action scaling."""

    def __init__(self, cfg, device):
        group = cfg.observations.policy
        walk = getattr(cfg, "stage1_revision", 0) in (25, 26, 27, 28) and cfg.commands.base_velocity.walking
        expected = POLICY_TERMS + (("gait_phase", "gait_frequency", "gait_duty") if walk else ())
        self.stage2 = getattr(cfg, "stage2_revision", None) in (1, 3)
        if self.stage2:
            if not walk or cfg.stage1_revision != 28:
                raise ValueError("Stage2 requires the V28 gait and holding observation layout.")
            expected += ("locomotion_mode", "gait_amplitude")
        terms = tuple(key for key, value in vars(group).items() if hasattr(value, "func"))
        if (
            terms != expected
            or group.history_length != HISTORY
            or group.history_order != "time"
            or not group.flatten_history_dim
            or list(cfg.actions.joint_pos.joint_names) != LEG_JOINTS
            or list(cfg.actions.wheel.joint_names) != WHEEL_JOINTS
            or any(
                list(term.params["asset_cfg"].joint_names) != LEG_JOINTS + WHEEL_JOINTS
                or not term.params["asset_cfg"].preserve_order
                for term in (group.joint_pos, group.joint_vel)
            )
        ):
            raise ValueError("Unexpected S10 observation or joint order for reflection.")
        # All four wheel, hipY and knee axes point along -Y. hipX points along -X.
        opposite = (1, 0, 3, 2)
        joints = [3 * leg + j for leg in opposite for j in range(3)] + [12 + leg for leg in opposite]
        signs = [-1, 1, 1] * 4 + [1] * 4
        self.actions = torch.tensor(joints, device=device)
        self.action_sign = torch.tensor(signs, device=device)
        # Angular velocity is axial, gravity is polar, yaw rate is axial.
        frame = list(range(9)) + [offset + i for offset in (9, 25, 41) for i in joints]
        frame += [57, 58] + [59 + leg for leg in opposite]
        self.frame_size = FRAME_SIZE
        if getattr(cfg, "stage1_revision", None) in (21, 22, 23, 24, 25, 26, 27, 28):
            # The three holding channels (one-hot in Stage2 V3) are reflection invariant.
            frame = frame[:59] + [59] + [60 + leg for leg in opposite]
            self.frame_size += 1
        if walk:
            # The two phase channels precede frequency, duty and any Stage2 inputs.
            phase = slice(self.frame_size, self.frame_size + 2)
            self.frame_size = STAGE2_FRAME_SIZE if self.stage2 else self.frame_size + 4
            frame.extend(range(len(frame), self.frame_size))
        self.frame = torch.tensor(frame, device=device)
        self.frame_sign = torch.tensor(
            [-1, 1, -1, 1, -1, 1, 1, -1, -1] + signs * 3 + [1] * (self.frame_size - 57), device=device
        )

        if walk:
            self.frame_sign[phase] = -1  # both amplitude-scaled clock terms shift half a cycle

    def policy(self, history):
        frames = history.unflatten(-1, (HISTORY, self.frame_size))
        return (frames.index_select(-1, self.frame) * self.frame_sign).flatten(-2)

    def action(self, values):
        return values.index_select(-1, self.actions) * self.action_sign


class SensorMirrorLoss:
    """RSL-RL symmetry hook. Keep the PPO batch intact and regularize the actor only."""

    use_data_augmentation = False
    use_mirror_loss = True

    def __init__(self, cfg, device):
        from .baseline_runner import PHASES

        self.reflection = SensorReflection(cfg, device)
        self.mirror_loss_coeff = cfg.mirror_loss_coeff
        self.turn_factor = getattr(cfg, "turn_mirror_factor", 1.0)
        self.stats = torch.zeros(len(PHASES), 2, device=device)

    def augment_batch(self, batch, original_batch_size):
        # The behavior policy did not sample reflected actions.
        pass

    def compute_loss(self, actor, batch, original_batch_size):
        from .baseline_runner import NOISE_SCALE_KEY, PHASE_KEY

        obs = batch.observations
        # PPO has just evaluated this exact minibatch with the current parameters.
        # Detach the original mean. The reflected branch never updates the Gaussian.
        target = self.reflection.action(actor.output_distribution_params[0].detach())
        mirrored = obs.copy()
        mirrored["policy"] = self.reflection.policy(obs["policy"])
        predicted = actor(mirrored, stochastic_output=False)
        active = obs[NOISE_SCALE_KEY].index_select(1, self.reflection.actions) > 0
        error = (predicted - target).float().masked_fill(~active, 0.0)
        row_mse = error.square().sum(1) / active.sum(1).clamp_min(1)
        with torch.no_grad():
            self.stats.index_add_(
                0, obs[PHASE_KEY].flatten().long(), torch.stack((row_mse, torch.ones_like(row_mse)), 1)
            )
        if self.turn_factor != 1.0:
            # Latest frame: 3 gyro + 3 gravity + (vx, vy, yaw). Use raw
            # commands, not the mirrored commands or post-normalization values.
            latest = obs["policy"][:, -self.reflection.frame_size :]
            turning = (latest[:, 8].abs() >= 0.10) & (obs[PHASE_KEY].flatten() == 0)
            factor = self.turn_factor
            if self.reflection.stage2:
                # The requested mode changes instantaneously. Use the actual gait
                # envelope in both transition directions to keep the loss continuous.
                drive = 1.0 - latest[:, STAGE2_AMPLITUDE].clamp(0.0, 1.0)
                factor = 1.0 + (self.turn_factor - 1.0) * drive
            row_mse = row_mse * torch.where(turning, factor, 1.0)
        return row_mse.mean()

    def write_stats(self, output, distributed):
        from .baseline_runner import PHASES

        if distributed:
            torch.distributed.all_reduce(self.stats)
        for name, (total, count) in zip(PHASES, self.stats.tolist(), strict=True):
            if count:
                output[f"{name}/mirror_mse"] = total / count
                output[f"{name}/mirror_samples"] = count
