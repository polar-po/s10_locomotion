"""Randomized rollout sources for supervised terrain learning. No estimator feedback."""

import numpy as np
import torch

from .data import TERRAINS
from .geometry import SIZE, heights, terrain_mesh

TRAIN_VARIANTS = 6
TRAIN_TILES = TRAIN_VARIANTS * len(TERRAINS)
ROUNDS = 2
ROUND_STEPS = 400
# One auto-reset step separating the reserved episodes, never a measurement.
CAPTURE_STEPS = ROUNDS * (ROUND_STEPS + 1) - 1
# Per episode, not per step. Only a subset of the stop sequences get pushed.
MOTIONS = ("drive", "drive_stop", "stop_restart", "stop", "push_stop", "brake_push")


def bank(seed, *, stairs=False):
    """Six training variants and two held-out variants per split and terrain."""
    result = []
    for group in range(TRAIN_VARIANTS + 2 * ROUNDS):
        for i, kind in enumerate(TERRAINS):
            seq = np.random.SeedSequence([seed, 101, group, i])
            key = int(seq.generate_state(1)[0])
            rng = np.random.default_rng(seq)
            sign = (-1) ** group
            # Cover easy, medium and hard gradients in both directions.
            band = (group // 2) % 3
            angle = rng.uniform(4 + 4 * band, min(8 + 4 * band, 15)) if group < TRAIN_VARIANTS else rng.uniform(6, 15)
            s = dict(kind=kind)
            if kind == "grade":
                s["slope_x_deg"] = sign * angle
            elif kind == "cross":
                s.update(slope_y_deg=sign * angle, slope_x_deg=rng.uniform(-6, 6))
            elif kind == "rough":
                s.update(rough_m=rng.uniform(0.015, 0.05), slope_x_deg=rng.uniform(-6, 6))
            elif kind == "wave":
                s.update(wave_m=rng.uniform(0.02, 0.055), slope_y_deg=rng.uniform(-4, 4))
            elif kind in ("v", "ridge"):
                s.update(angle=angle, slope_x_deg=rng.uniform(-5, 5) if group % 2 else 0.0)
            elif kind == "patch":
                s.update(angle=sign * angle, side=(-1) ** ((group // 2) + (group >= TRAIN_VARIANTS and group % 2)))
                if group >= 2:
                    s["pitch_m"] = float(rng.integers(12, 23)) / 10
            elif kind == "step":
                s["height"] = sign * rng.uniform(0.02, 0.065)
                if group >= 2:
                    s["pitch_m"] = float(rng.integers(9, 21)) / 10
                if stairs and group >= TRAIN_VARIANTS + ROUNDS:
                    s = dict(kind=kind, vertical=True, height=sign * rng.uniform(0.025, 0.05))
            result.append(dict(surface=s, sample_seed=key))
    return result


def split_size(n):
    return (len(MOTIONS) if n >= 256 else 2) * len(TERRAINS)


def round_index(step):
    return min(step // (ROUND_STEPS + 1), ROUNDS - 1)


def held_out_schedule(ids, n, wave=0):
    block = (ids % split_size(n)) // len(TERRAINS)
    # Swap clean/noisy actor observations for every held-out motion in round two.
    motion = (ids % len(TERRAINS) + block) % len(MOTIONS)
    return motion, (block + wave) % 2


def reserved_tiles(ids, n, wave):
    split = ids // split_size(n)
    return TRAIN_TILES + (ROUNDS * split + wave) * len(TERRAINS) + ids % len(TERRAINS)


def choose_tiles(ids, n, wave):
    tiles = torch.randint(TRAIN_TILES, ids.shape, device=ids.device)
    # Startup material, inertia and CoM randomizations belong to one split for the whole run.
    return torch.where(ids < 2 * split_size(n), reserved_tiles(ids, n, wave), tiles)


def episode_timeout(env):
    term = env.command_manager.get_term("base_velocity")
    due = env.episode_length_buf >= term.timeout_steps
    if env.common_step_counter == ROUND_STEPS + 1:
        due[: 2 * split_size(env.num_envs)] = True
    return due


def spawn(grid, tiles):
    """Jitter across broad surfaces. Repeatedly straddle or approach narrow features."""
    dev = grid.device
    kind = tiles % len(TERRAINS)
    u = 2 * torch.rand(len(tiles), 5, device=dev) - 1
    x, y, yaw = 2.2 * u[:, 0], 1.5 * u[:, 1], torch.pi * u[:, 2]
    edge = (kind == TERRAINS.index("v")) | (kind == TERRAINS.index("ridge"))
    y = torch.where(edge, 0.22 * u[:, 1], y)
    step = kind == TERRAINS.index("step")
    patch = kind == TERRAINS.index("patch")
    # Step bevel occupies [0, 0.1]. Start with the front or rear axle near it.
    near = 0.05 + torch.where(u[:, 3] < 0, -0.24, 0.24) + 0.14 * u[:, 0]
    x = torch.where(step, near, torch.where(patch, 0.2 + 0.48 * u[:, 0], x))
    y = torch.where(patch, 0.16 * u[:, 1], y)
    local = edge | step | patch
    yaw = torch.where(local, 0.48 * u[:, 2] + (u[:, 4] > 0) * torch.pi, yaw)
    # Upper bound on the mesh over a square covering the four initial wheels.
    ix = ((x + SIZE[0] / 2) * 10).round().long()
    iy = ((y + SIZE[1] / 2) * 10).round().long()
    delta = torch.arange(-5, 6, device=dev)
    z = grid[
        tiles[:, None, None], ix[:, None, None] + delta[None, :, None], iy[:, None, None] + delta[None, None, :]
    ].amax((1, 2))
    return torch.stack((x, y, z + 0.02), 1), yaw


def sample_command(motion, phase, *, walking=False):
    """Sequences include sustained drive, slow traversals, stops, restarts and turns."""
    u = torch.rand(len(motion), 6, device=motion.device)
    stop = (
        (motion == 3)
        | (motion == 4)
        | (((motion == 1) | (motion == 5)) & (phase % 2 == 1))
        | ((motion == 2) & (phase % 2 == 0))
    )
    vx = (0.12 + 1.38 * u[:, 0]) * torch.where(u[:, 1] < 0.5, -1, 1)
    yaw = (0.15 + 0.85 * u[:, 2]) * torch.where(u[:, 3] < 0.5, -1, 1)
    # 45% straight, 20% yaw, 35% combined. No lateral command on Drive.
    vx[(u[:, 4] >= 0.45) & (u[:, 4] < 0.65)] = 0
    yaw[u[:, 4] < 0.45] = 0
    cmd = torch.stack((vx, torch.zeros_like(vx), yaw), 1)
    if walking:
        # Reserve 15% of moving draws for a pure lateral Walk command.
        lateral = u[:, 4] < 0.15
        cmd[:, 0] /= 1.5
        cmd[:, 2] *= 0.8
        cmd[lateral, 0] = 0
        cmd[lateral, 1] = (0.05 + 0.20 * u[lateral, 0]) * torch.where(u[lateral, 1] < 0.5, -1, 1)
    cmd[stop] = 0
    duration = torch.where(stop, 4.0 + 2.5 * u[:, 5], 1.2 + 2.8 * u[:, 5])
    return cmd, duration


def outside_tile(env):
    from ..sensor_measurements import tensor

    xy = tensor(env.scene["robot"].data.root_pos_w)[:, :2] - env.scene.env_origins[:, :2]
    return (xy.abs() >= xy.new_tensor(SIZE) / 2 - 0.7).any(1)


def configure(cfg, args):
    from isaaclab.envs.mdp import reset_root_state_uniform
    from isaaclab.terrains import TerrainGeneratorCfg
    from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

    from ..baseline_runner import control_contract
    from ..stop_recovery_evaluation import evaluation_components
    from ..tasks.locomotion.config.s10.stage1.sensor_control import SensorControlCommand, indices, tensor

    before = control_contract(cfg)
    walking = cfg.commands.base_velocity.walking
    tiles = bank(args.seed, stairs=getattr(args, "stairs", False))
    grids = np.stack([heights(c["surface"], c["sample_seed"]) for c in tiles])
    Terrain, _, _ = evaluation_components()

    class RandomReset(reset_root_state_uniform):
        def __call__(self, env, env_ids, pose_range, velocity_range):
            ids = indices(env, env_ids)
            terrain = env.scene.terrain
            if not hasattr(self, "_ground_grid"):
                self._ground_grid = torch.as_tensor(grids, dtype=torch.float32, device=env.device)
            cols = choose_tiles(ids, env.num_envs, round_index(env.common_step_counter))
            terrain.terrain_types[ids] = cols
            terrain.env_origins[ids] = terrain.terrain_origins[0, cols]
            offset, yaw = spawn(self._ground_grid, cols)
            robot = env.scene["robot"]
            default = tensor(robot.data.default_root_pose)[ids]
            xyz = default[:, :3] + terrain.env_origins[ids] + offset
            zero = torch.zeros_like(yaw)
            quat = quat_mul(default[:, 3:7], quat_from_euler_xyz(zero, zero, yaw))
            robot.write_root_pose_to_sim_index(root_pose=torch.cat((xyz, quat), 1), env_ids=ids)
            robot.write_root_velocity_to_sim_index(
                root_velocity=tensor(robot.data.default_root_vel)[ids].clone(), env_ids=ids
            )

    class OnlineCommand(SensorControlCommand):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.motion = torch.zeros_like(self.command_counter)
            self.sensor_noise_factor = torch.zeros_like(self.time_left)
            self.measurement_noise = torch.zeros_like(self.time_left)
            self.probe_std = torch.zeros_like(self.time_left)
            self.push_after = torch.zeros_like(self.time_left)
            self.pushed = torch.zeros_like(self.stop)
            self.timeout_steps = torch.full_like(self.command_counter, 700)

        def reset(self, env_ids=None):
            ids = indices(self._env, env_ids)
            u = torch.rand(len(ids), 5, device=self.device)
            # Reserve both clean and noisy actor trajectories in each held-out split.
            tiles_here = self._env.scene.terrain.terrain_types[ids]
            held = tiles_here >= TRAIN_TILES
            schedule, noise = held_out_schedule(ids, self.num_envs, round_index(self._env.common_step_counter))
            # Desynchronize resets and avoid training the whole batch only on
            # startup transients every 12 seconds.
            self.timeout_steps[ids] = torch.where(held, 700, torch.randint(500, 701, (len(ids),), device=self.device))
            self.motion[ids] = torch.where(held, schedule, (u[:, 0] * len(MOTIONS)).long())
            self.sensor_noise_factor[ids] = torch.where(held, noise, u[:, 1] > 0.35).float()
            self.measurement_noise[ids] = torch.randint(2, (len(ids),), device=self.device).float()
            self.probe_std[ids] = torch.where(held | (u[:, 2] < 0.60), 0.0, 0.015 + 0.045 * u[:, 3])
            self.push_after[ids] = 0.6 + 1.8 * u[:, 4]
            self.pushed[ids] = False
            return super().reset(ids)

        def _resample_command(self, env_ids):
            ids = indices(self._env, env_ids)
            command, self.time_left[ids] = sample_command(self.motion[ids], self.command_counter[ids], walking=walking)
            if walking:
                # Evaluation-only transfer to a frozen Walk actor.
                command = self.feasible_command(command)
            self.requested[ids] = command

    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        seed=args.seed,
        size=SIZE,
        num_rows=1,
        num_cols=len(tiles),
        border_width=0.0,
        curriculum=True,
        use_cache=False,
        sub_terrains={f"tile_{i:02d}": Terrain(proportion=1 / len(tiles), **c) for i, c in enumerate(tiles)},
    )
    for tile in cfg.scene.terrain.terrain_generator.sub_terrains.values():
        tile.function = terrain_mesh
        tile.convert_to_heightfield = False
        tile.size = SIZE
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.commands.base_velocity.class_type = OnlineCommand
    cfg.commands.base_velocity.debug_vis = False
    cfg.events.randomize_reset_base.func = RandomReset
    cfg.events.randomize_reset_base.params = {"pose_range": {}, "velocity_range": {}}
    for name in vars(cfg.curriculum):
        setattr(cfg.curriculum, name, None)
    cfg.terminations.terrain_out_of_bounds.func = outside_tile
    cfg.terminations.terrain_out_of_bounds.params = {}
    cfg.observations.policy.enable_corruption = True
    cfg.episode_length_s = 14.0
    cfg.terminations.time_out.func = episode_timeout
    cfg.terminations.time_out.params = {}
    cfg.validate()
    if control_contract(cfg) != before:
        raise ValueError("Online collection changed the policy control contract")
    return grids
