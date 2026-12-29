"""Independent progression for Drive and Walk. Shared episodes use the easier row."""

import torch

from ..stage1.commands import indices

DRIVE, WALK, TO_WALK, TO_DRIVE, REPEAT = range(5)


def schedule(env):
    # Same absolute PPO iteration convention as the Walk cost ramp, including resume.
    origin, offset, steps = getattr(env, "walk_schedule", (0, 0, 24))
    iteration = offset + max(0, getattr(env, "common_step_counter", 0) - origin - 1) // steps
    begin, full, complex_at = env.cfg.mode_schedule
    return min(1.0, max(0.0, (iteration - begin) / (full - begin))), iteration >= complex_at


def sample_routes(draw, fractions, progress):
    """Shift the unallocated switching probability to the two single-mode arms."""
    d, w, dw, wd, repeat = fractions
    single = 1.0 - progress * (dw + wd + repeat)
    probabilities = (single * d / (d + w), single * w / (d + w), dw * progress, wd * progress, repeat * progress)
    return torch.searchsorted(draw.new_tensor(probabilities).cumsum(0), draw, right=True).clamp_max(REPEAT)


def mode_terrain_levels(env, env_ids):
    """Called before the reset event chooses a spawn position on the selected tile.

    Distance is integrated in the commanded body direction. Turning, retracing a
    path, and rolling downhill while stopped must not bias the promotion test.
    """
    ids = indices(env, env_ids)
    term = env.command_manager.get_term("base_velocity")
    terrain = env.scene.terrain
    route = term.route[ids]
    expected = term.commanded_distance[ids]
    progress = term.distance_along_command[ids]
    valid = (env.episode_length_buf[ids] > 0) & (route <= WALK) & (expected > 0.05)
    failed = env.termination_manager.terminated[ids]
    up = valid & ~failed & (progress > terrain.cfg.terrain_generator.size[0] / 2) & (progress >= 0.5 * expected)
    down = valid & (failed | (progress < 0.5 * expected))
    terrain.update_env_origins(ids, up, down)
    pure = ids[valid]
    term.mode_levels[pure, route[valid]] = terrain.terrain_levels[pure]
    fraction, _ = schedule(env)
    choice = sample_routes(torch.rand(len(ids), device=env.device), env.cfg.mode_fractions, fraction)
    term.route[ids] = choice
    levels = term.mode_levels[ids]
    level = torch.where(choice == DRIVE, levels[:, 0], levels[:, 1])
    terrain.terrain_levels[ids] = torch.where(choice >= TO_WALK, levels.amin(1), level)
    terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]
    env.scene.env_origins[ids] = terrain.env_origins[ids]
    return terrain.terrain_levels.float().mean()
