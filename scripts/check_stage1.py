"""사용자가 실행하는 1단계 물리 점검: 정책·학습 없이 0 행동으로 기본 자세를 확인합니다."""

import argparse
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import trimesh

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import EventTermCfg

from isaaclab_tasks.utils import resolve_task_config

import s10_locomotion.tasks  # noqa: F401
from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import roll_pitch, wheel_ground


def check_flat_terrain(difficulty, cfg):
    """MuJoCo가 부피를 계산할 수 있는 점검용 바닥입니다. 윗면은 z=0입니다."""
    thickness = 0.2
    mesh = trimesh.creation.box(extents=(*cfg.size, thickness))
    mesh.apply_translation((cfg.size[0] / 2, cfg.size[1] / 2, -thickness / 2))
    return [mesh], np.array([cfg.size[0] / 2, cfg.size[1] / 2, 0.0])


def configure_check(cfg, randomized=False):
    """평지·명령 0을 고정하고 기본 점검에서는 물성·모터 랜덤화를 끕니다."""
    cfg.scene.num_envs = 1
    generator = cfg.scene.terrain.terrain_generator
    generator.sub_terrains = {"flat": generator.sub_terrains["flat"]}
    generator.sub_terrains["flat"].proportion = 1.0
    generator.sub_terrains["flat"].function = check_flat_terrain
    generator.num_rows = generator.num_cols = 1
    cfg.curriculum.forward_speed = None
    command = cfg.commands.base_velocity
    command.curriculum_enabled = False
    command.initial_progress = 0.0
    command.initial_ranges = ((0.0, 0.0),) * 3
    command.ranges.lin_vel_x = command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)
    cfg.events.randomize_push_robot = None
    cfg.observations.policy.enable_corruption = False
    if not randomized:
        for name, term in list(vars(cfg.events).items()):
            if isinstance(term, EventTermCfg) and term.mode == "startup":
                setattr(cfg.events, name, None)
        cfg.events.randomize_actuator_gains = None
        cfg.events.randomize_reset_joints.params["position_range"] = (0.0, 0.0)
        cfg.events.randomize_reset_base.params["pose_range"] = {
            key: (0.0, 0.0) for key in ("x", "y", "roll", "pitch", "yaw")
        }
        for actuator in cfg.scene.robot.actuators.values():
            actuator.motor_strength = actuator.PD_random_range = (1.0, 1.0)
            actuator.pos_bias_range = (0.0, 0.0)
            actuator.min_delay = actuator.max_delay = 0
            actuator.t_n_vel_range = (0.35, 0.35)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=("Research-S10-Stage1-Drive", "Research-S10-Stage1-Walk"), default="Research-S10-Stage1-Drive"
    )
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--randomized", action="store_true", help="물성·모터의 학습용 랜덤화도 적용합니다.")
    parser.add_argument("--output", type=Path, help="JSON 저장 경로. 기존 파일은 덮어쓰지 않습니다.")
    add_launcher_args(parser)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 1.0:
        parser.error("--seconds는 1 이상의 유한한 값이어야 합니다.")
    if args.output and args.output.exists():
        parser.error("출력 파일이 이미 존재합니다. 다른 경로를 지정하세요.")
    if args.visualizer is None:
        args.visualizer = ["none"]
    args.video = False
    args.video_length = None
    args.real_time = args.visualizer != ["none"]
    cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=())
    configure_check(cfg, args.randomized)
    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg)
        try:
            env.reset()
            base = env.unwrapped
            robot = base.scene["robot"]
            term = base.command_manager.get_term("base_velocity")
            actions = torch.zeros((1, 16), device=base.device)
            samples, resets = [], 0
            if args.visualizer != ["none"]:
                from s10_locomotion.playback import frame_robot

                frame_robot(base)
            with torch.inference_mode():
                for step in range(math.ceil(args.seconds / base.step_dt)):
                    if not base.sim.is_running():
                        break
                    started = time.perf_counter()
                    _, _, terminated, truncated, _ = env.step(actions)
                    resets += int((terminated | truncated).sum())
                    if step * base.step_dt >= 0.8:
                        height = robot.data.root_pos_w.torch[:, 2] - wheel_ground(base, term.wheel_ids).mean(dim=1)
                        angles = torch.rad2deg(roll_pitch(robot.data).abs())
                        error = (
                            (
                                robot.data.joint_pos.torch[:, term.leg_ids]
                                - robot.data.default_joint_pos.torch[:, term.leg_ids]
                            )
                            .abs()
                            .amax(dim=1)
                        )
                        samples.append(torch.stack((height, angles[:, 0], angles[:, 1], error), dim=1))
                    if args.real_time:
                        time.sleep(max(0.0, base.step_dt - (time.perf_counter() - started)))
            if not samples:
                print("0.8초의 초기 안정화 구간 전에 창이 닫혀 측정값이 없습니다.")
                return
            values = torch.cat(samples).cpu()
            result = {
                "task": args.task,
                "revision": cfg.stage1_revision,
                "randomized": args.randomized,
                "seconds": args.seconds,
                "automatic_resets": resets,
                "height_m_min_max": [values[:, 0].min().item(), values[:, 0].max().item()],
                "roll_deg_max": values[:, 1].max().item(),
                "pitch_deg_max": values[:, 2].max().item(),
                "joint_error_rad_max": values[:, 3].max().item(),
                "note": "0행동의 물리 점검입니다. 학습된 정책 성능이나 랜덤화 전체 범위의 검증이 아닙니다.",
            }
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x") as output:
                    json.dump(result, output, ensure_ascii=False, indent=2)
        finally:
            env.close()


if __name__ == "__main__":
    main()
