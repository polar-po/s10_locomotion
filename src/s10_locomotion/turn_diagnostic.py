"""학습 정책 없이 기준 자세와 기구학 바퀴 명령을 확인하는 별도 진단입니다."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab.utils import replace

from s10_locomotion.assets.paths import URDF_PATH
from s10_locomotion.assets.s10_cfg import DEEPROBOTICS_S10_CFG
from s10_locomotion.assets.stage1_model import nominal_joint_positions
from s10_locomotion.control_telemetry import PLOT_HELP, ControlTelemetry, write_control_report
from s10_locomotion.tasks.locomotion.config.s10.stage1.actions import KinematicWheelVelocityAction
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import Stage1VelocityCommand
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v6 import S10Stage1DriveV6EnvCfg


class DiagnosticCommand(Stage1VelocityCommand):
    """명령은 진단 루프에서만 지정합니다. 타일용 커리큘럼 지표는 사용하지 않습니다."""

    diagnostic_settled = False

    def _resample_command(self, env_ids):
        pass

    def _update_command(self):
        pass

    def _update_metrics(self):
        # 원래 지표는 generator 타일 경계를 전제로 합니다. 이 진단은 무한 평지입니다.
        pass


class DiagnosticWheelAction(KinematicWheelVelocityAction):
    """진단에서만 기준속도 배율을 적용합니다. 잔차는 루프에서 항상 0을 전달합니다."""

    def process_actions(self, actions):
        super().process_actions(actions)
        self.base_velocity.mul_(self.cfg.reference_scale)
        self._processed_actions = self._raw_actions * self._scale + self._offset + self.base_velocity
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])


def turn_schedule(t, yaw=0.4, hold=6.0, settle=2.0, ramp=0.3):
    """정지→좌회전→정지→우회전→정지. 반환: yaw, 구간, 정상 구간 여부."""
    for start, sign, label in ((settle, 1, "left"), (2 * settle + hold, -1, "right")):
        age = t - start
        if 0 <= age < hold:
            envelope = min(1.0, age / ramp, (hold - age) / ramp)
            return sign * yaw * envelope, label, ramp + 0.5 <= age < hold - ramp
    return 0.0, "stop", False


def stance_geometry():
    """URDF 순기구학으로 바퀴 중심을 구합니다. 접촉·하중에 따른 변형은 포함하지 않습니다."""
    root = ET.parse(URDF_PATH).getroot()
    result = {}
    for label, settings in (
        ("stage1", nominal_joint_positions()),
        ("deep_original", DEEPROBOTICS_S10_CFG.init_state.joint_pos),
    ):
        points = []
        for leg in ("fl", "fr", "hl", "hr"):
            pose = np.eye(4)
            for kind in ("hipx", "hipy", "knee", "wheel"):
                name = f"{leg}_{kind}_joint"
                joint = root.find(f"joint[@name='{name}']")
                origin = joint.find("origin")
                transform = np.eye(4)
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
                values = [value for pattern, value in settings.items() if re.fullmatch(pattern, name)]
                if len(values) != 1:
                    raise ValueError(f"기준 관절각을 하나로 결정할 수 없습니다: {name}")
                motion = np.eye(4)
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                motion[:3, :3] = Rotation.from_rotvec(axis * values[0]).as_matrix()
                pose = pose @ transform @ motion
            points.append(pose[:3, 3])
        points = np.array(points)
        result[label] = {
            "wheel_centers_body_m": points.tolist(),
            "front_track_m": float(points[0, 1] - points[1, 1]),
            "rear_track_m": float(points[2, 1] - points[3, 1]),
        }
    return result


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("유한한 양수가 필요합니다.")
    return number


def parse_args(argv=None):
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="존재하지 않는 새 결과 폴더")
    parser.add_argument("--yaw", type=positive, default=0.4, help="좌/우 명령 크기 [rad/s]")
    parser.add_argument("--hold", type=positive, default=6.0, help="각 회전 구간 [s], 양 끝 ramp 포함")
    parser.add_argument("--settle", type=positive, default=2.0, help="초기·중간·마지막 정지 구간 [s]")
    parser.add_argument("--ramp", type=positive, default=0.3, help="회전 명령 상승/하강 시간 [s]")
    parser.add_argument("--wheel-speed-scale", type=positive, default=1.0, help="진단에서만 바퀴 기준속도 배율")
    parser.add_argument("--wheel-kd", type=positive, help="진단에서만 바퀴 속도 게인 (기본 0.8)")
    parser.add_argument("--friction", type=positive, default=0.8, help="로봇 마찰계수, 바닥 1.0과 multiply")
    parser.add_argument("--fast", action="store_true", help="실시간 제한 없이 진행")
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    if args.hold <= 2 * args.ramp + 0.5:
        parser.error("--hold는 2 * ramp + 0.5초보다 길어야 합니다.")
    if args.output.expanduser().exists():
        parser.error("기존 결과를 보존하기 위해 새 --output 경로가 필요합니다.")
    if args.visualizer is None:
        args.visualizer = ["newton_gl"]
    return args


def diagnostic_config(args):
    """새 인스턴스에만 적용합니다. 기존 Task의 학습 설정은 수정하지 않습니다."""
    import isaaclab.sim as sim_utils

    from isaaclab_tasks.utils.hydra import resolve_presets

    # launch_simulation은 PresetCfg의 모든 후보를 순회합니다. 먼저 학습/Play와
    # 같은 default(Newton MJWarp)를 선택해야 PhysX 후보들을 동시에 검사하지 않습니다.
    cfg = resolve_presets(S10Stage1DriveV6EnvCfg())
    cfg.seed = 42
    cfg.scene.num_envs = 1
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.terrain.env_spacing = 4.0
    cfg.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
        static_friction=1.0,
        dynamic_friction=1.0,
        restitution=0.0,
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
    )
    cfg.scene.robot.spawn.physics_material = replace(
        cfg.scene.terrain.physics_material,
        static_friction=args.friction,
        dynamic_friction=args.friction,
    )
    for name, term in vars(cfg.events).items():
        if term is not None and name not in ("randomize_reset_base", "randomize_reset_joints"):
            setattr(cfg.events, name, None)
    cfg.events.randomize_reset_base.params["pose_range"] = {
        axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    cfg.events.randomize_reset_joints.params["position_range"] = (0.0, 0.0)
    for actuator in cfg.scene.robot.actuators.values():
        actuator.motor_strength = actuator.PD_random_range = (1.0, 1.0)
        actuator.pos_bias_range = (0.0, 0.0)
        actuator.t_n_vel_range = (0.35, 0.35)
        actuator.min_delay = actuator.max_delay = 0
    if args.wheel_kd is not None:
        cfg.scene.robot.actuators["wheel"].damping = args.wheel_kd
    cfg.commands.base_velocity.class_type = DiagnosticCommand
    cfg.commands.base_velocity.curriculum_enabled = False
    cfg.commands.base_velocity.debug_vis = False
    cfg.curriculum.forward_speed = None
    cfg.terminations.time_out = None
    cfg.terminations.terrain_out_of_bounds = None
    cfg.actions.joint_vel.class_type = DiagnosticWheelAction
    cfg.actions.joint_vel.reference_scale = args.wheel_speed_scale
    cfg.observations.policy.enable_corruption = False
    cfg.observations.critic.enable_corruption = False
    cfg.validate()
    return cfg


def main(argv=None):
    args = parse_args(argv)
    cfg = diagnostic_config(args)
    from isaaclab.app import launch_simulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.utils.io import dump_yaml

    from s10_locomotion.playback import frame_robot

    total = 3 * args.settle + 2 * args.hold
    print(f"정책 없이 기준 자세 유지 / 잔차 0. 정지→좌회전→정지→우회전→정지, {total:g}초")
    print(
        f"yaw=±{args.yaw:g}, 기준속도 배율={args.wheel_speed_scale:g}, "
        f"wheel Kd={cfg.scene.robot.actuators['wheel'].damping:g}"
    )
    print("고정 물성·지연 0의 진단입니다. 학습 랜덤화 조건에서의 성능을 뜻하지 않습니다.")
    with launch_simulation(cfg, args):
        env = ManagerBasedRLEnv(cfg=cfg)
        recorder = None
        status = "interrupted"
        try:
            obs, _ = env.reset()
            recorder = ControlTelemetry(env, args.output)
            dump_yaml(str(recorder.output / "env.yaml"), cfg)
            metadata = {
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "nominal_geometry": stance_geometry(),
                "wheel_order": cfg.wheel_joint_names,
                "timing": "before: observation/command/state; after: response and final-substep torque",
                "reward_columns": "weighted contribution before dt multiplication (reward/s)",
                "motor_profile": "strength=1, PD scale=1, bias=0, delay=0, t_n_vel=0.35",
            }
            (recorder.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
            recorder.attach_live_plots()
            frame_robot(env)
            print(PLOT_HELP)
            action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
            term = env.command_manager.get_term("base_velocity")
            previous = None
            with torch.inference_mode():
                for index in range(math.ceil(total / env.step_dt)):
                    if not env.sim.is_running():
                        break
                    started = time.monotonic()
                    t = index * env.step_dt
                    yaw, label, settled = turn_schedule(t, args.yaw, args.hold, args.settle, args.ramp)
                    term.vel_command_b.zero_()
                    term.vel_command_b[:, 2] = yaw
                    term.target.copy_(term.vel_command_b)
                    term.diagnostic_settled = settled
                    term.segment_age.fill_(t)
                    if label != previous:
                        print(f"t={t:.2f}s: {label}")
                        previous = label
                    recorder.begin(obs, action)
                    obs, _, terminated, truncated, _ = env.step(action)
                    dones = terminated | truncated
                    recorder.end(dones)
                    if dones.any():
                        status = "terminated"
                        print("넘어짐/종료 조건이 감지되어 중단했습니다. reset 행은 요약에서 제외합니다.")
                        break
                    if not args.fast:
                        time.sleep(max(0.0, env.step_dt - (time.monotonic() - started)))
                else:
                    status = "completed"
        except KeyboardInterrupt:
            pass
        except Exception:
            status = "error"
            raise
        finally:
            env.close()
            if recorder is not None:
                recorder.close()
                (recorder.output / "status.json").write_text(json.dumps({"status": status, "rows": recorder.rows}))
                write_control_report(recorder.output)
                print(f"진단 {status}: {recorder.output}")


if __name__ == "__main__":
    main()
