"""별도 프로세스에서만 호출하는 Newton·OVPhysX·Isaac Sim PhysX 기록기입니다."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
import sys
from pathlib import Path

from .physics import (
    BACKEND_MODULES,
    BACKENDS,
    DECIMATION,
    DT,
    JOINTS,
    PROFILES,
    STEPS,
    fingerprint,
    inertia_in_link,
    protocol,
)


def config_json(value):
    """무한대 설정값은 문자열로 남기며 측정 데이터의 NaN 검사는 별도로 수행합니다."""
    value = json.loads(json.dumps(value, default=str))
    if isinstance(value, dict):
        return {key: config_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [config_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def collect_steps(sim, scene, robot, contacts, joint_ids, sensor_ids, wheel_ids, target_q, target_qd):
    """명령 입력→액추에이터 계산→물리 step→상태 기록의 순서를 유지합니다."""
    import numpy as np
    import torch

    expected = (STEPS, len(JOINTS))
    if any(np.shape(value) != expected or not np.isfinite(value).all() for value in (target_q, target_qd)):
        raise ValueError(f"목표 명령은 유한한 {expected} 배열이어야 합니다.")
    data = robot.data
    device = data.joint_pos.torch.device
    q_targets = torch.as_tensor(target_q, dtype=torch.float32, device=device)
    qd_targets = torch.as_tensor(target_qd, dtype=torch.float32, device=device)
    # ActuatorCollection.command는 현재 Lab에 없습니다. 실제 공개 명령 객체를 사용합니다.
    commands = robot.actuators.target_command
    rows = {
        key: []
        for key in (
            "pre_q",
            "pre_qd",
            "q",
            "qd",
            "root_pose",
            "root_velocity",
            "torque",
            "contact_normal_force",
            "wheel_position",
        )
    }

    def read(value):
        return value.detach().cpu().numpy().copy()

    with torch.inference_mode():
        for step in range(STEPS):
            if not sim.is_running():
                raise RuntimeError(f"기록이 중단됐습니다: {step}/{STEPS}")
            rows["pre_q"].append(read(data.joint_pos.torch[0, joint_ids]))
            rows["pre_qd"].append(read(data.joint_vel.torch[0, joint_ids]))
            commands.set_position_index(value=q_targets[step : step + 1], joint_ids=joint_ids)
            commands.set_velocity_index(value=qd_targets[step : step + 1], joint_ids=joint_ids)
            # write_data_to_sim에서 PD·지연·클리핑이 계산됩니다. 그 직후 출력을 읽습니다.
            scene.write_data_to_sim()
            rows["torque"].append(read(robot.actuators.applied_effort.torch[0, joint_ids]))
            sim.step(render=False)
            scene.update(DT)
            rows["q"].append(read(data.joint_pos.torch[0, joint_ids]))
            rows["qd"].append(read(data.joint_vel.torch[0, joint_ids]))
            rows["root_pose"].append(read(data.root_link_pose_w.torch[0]))
            rows["root_velocity"].append(read(data.root_link_vel_w.torch[0]))
            normal = contacts.data.net_normal_forces_w
            if normal is None:
                raise RuntimeError("공통 법선 접촉력 데이터를 제공하지 않는 런타임입니다.")
            rows["contact_normal_force"].append(read(normal.torch[0, sensor_ids]))
            rows["wheel_position"].append(read(data.body_link_pos_w.torch[0, wheel_ids]))
    return {key: np.stack(value) for key, value in rows.items()}


def runtime_probe(backend, device="cuda:0"):
    """패키지·CUDA 가용성만 점검합니다. SimulationApp을 생성하지 않습니다."""
    if backend not in BACKENDS:
        raise ValueError(backend)
    required = [
        "isaaclab",
        "isaaclab_tasks",
        "isaaclab_newton",
        "isaaclab_physx",
        "isaaclab_ov",
        "torch",
        "numpy",
        "matplotlib",
        "scipy",
        "pxr",
    ]
    required += {
        "newton_mjwarp": ["newton", "mujoco_warp"],
        "ovphysx": ["ovphysx"],
        "isaacsim_physx": ["isaacsim.simulation_app"],
    }[backend]
    missing = []
    for name in required:
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(name)
        except (ImportError, ValueError, AttributeError):
            missing.append(name)
    cuda = False
    if "torch" not in missing:
        import torch

        selected = torch.device(device)
        cuda = (
            selected.type == "cuda" and torch.cuda.is_available() and (selected.index or 0) < torch.cuda.device_count()
        )
    versions = {}
    for name in ("isaaclab", "torch", "numpy", "newton", "mujoco-warp", "warp-lang", "ovphysx", "isaacsim"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "status": "ready_to_attempt" if not missing and cuda else "unavailable",
        "backend": backend,
        "python": sys.executable,
        "versions": versions,
        "missing_modules": missing,
        "cuda_available": cuda,
        "requested_device": device,
        "isaaclab_source": str(Path(importlib.util.find_spec("isaaclab").origin).resolve())
        if "isaaclab" not in missing
        else None,
        "note": "사전 점검 통과는 실제 backend 초기화·시뮬레이션 성공을 뜻하지 않습니다.",
    }


def record_physics(backend, case, profile, output, device):
    # 의도적으로 이 함수 내부에서만 시뮬레이터 모듈을 불러옵니다.
    import argparse

    import numpy as np
    import torch
    from pxr import UsdPhysics

    import isaaclab
    import isaaclab.sim as sim_utils
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.utils import configclass, instantiate, replace
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg

    from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

    from s10_locomotion.assets.s10_cfg import DEEPROBOTICS_S10_CFG
    from s10_locomotion.assets.stage1_model import STAGE1_USD_PATH, nominal_joint_positions

    from .physics import load_record, save_record, targets

    output = Path(output)
    contract = protocol(case, profile)
    project = Path(__file__).resolve().parents[3]
    shared = Path(isaaclab.__file__).resolve().parents[2]
    frozen = fingerprint(project, STAGE1_USD_PATH, shared)
    torch.manual_seed(contract["seed"])
    motor = PROFILES[profile]
    material = sim_utils.RigidBodyMaterialCfg(
        **contract["material"],
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
    )
    robot_cfg = replace(DEEPROBOTICS_S10_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    robot_cfg.spawn = replace(
        robot_cfg.spawn,
        usd_path=str(STAGE1_USD_PATH),
        physics_material=material,
        fix_root_link=False,
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=1
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    )
    robot_cfg.init_state = replace(
        robot_cfg.init_state,
        pos=(0.0, 0.0, contract["spawn_z"]),
        joint_pos=nominal_joint_positions(),
        joint_vel={".*": 0.0},
    )
    for name, cfg in robot_cfg.actuators.items():
        cfg.motor_strength = (motor["strength"],) * 2
        cfg.PD_random_range = (motor["pd_scale"],) * 2
        cfg.pos_bias_range = (motor["bias"],) * 2
        cfg.t_n_vel_range = (motor["battery"],) * 2
        cfg.min_delay = cfg.max_delay = motor["leg_delay" if name == "joint" else "wheel_delay"]

    @configclass
    class CheckSceneCfg(InteractiveSceneCfg):
        robot = robot_cfg
        contacts = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*",
            update_period=0.0,
            history_length=1,
            debug_vis=False,
            max_contact_data_count_per_prim=64,
        )

    scene_cfg = CheckSceneCfg(num_envs=1, env_spacing=4.0)
    for name in ("floor", "obstacle"):
        shape = contract[name]
        if shape is not None:
            setattr(
                scene_cfg,
                name,
                AssetBaseCfg(
                    prim_path=f"/World/{name}",
                    spawn=sim_utils.CuboidCfg(
                        size=tuple(shape["size"]),
                        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                        physics_material=material,
                    ),
                    init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(shape["pos"])),
                ),
            )
    physics = getattr(RoughPhysicsCfg(), backend)
    sim_cfg = sim_utils.SimulationCfg(
        dt=DT,
        gravity=tuple(contract["gravity"]),
        device=device,
        # 새 preset 인스턴스에서 꺼낸 독립 설정입니다. NewtonCfg는 class_type 재전달을 금지합니다.
        physics=physics,
        use_newton_actuators=False,
        render_interval=DECIMATION,
    )
    # backend를 자동 선택하는 --physics physx는 사용하지 않습니다.
    launcher_parser = argparse.ArgumentParser()
    add_launcher_args(launcher_parser)
    launcher_args = launcher_parser.parse_args(["--viz", "none", "--device", device])
    target_q, target_qd = targets(case)

    with launch_simulation(sim_cfg, launcher_args):
        sim = sim_utils.SimulationContext(sim_cfg)
        try:
            actual_module = sim.physics_manager.__module__
            prefix = BACKEND_MODULES[backend]
            if not actual_module.startswith(prefix):
                raise RuntimeError(f"요청과 다른 실제 backend입니다: {actual_module}")
            if not sim.device.startswith("cuda"):
                raise RuntimeError(f"CUDA 대신 다른 장치가 선택됐습니다: {sim.device}")
            if not math.isclose(sim.get_physics_dt(), DT, rel_tol=0, abs_tol=1e-12):
                raise RuntimeError("요청과 다른 물리 갱신 주기입니다.")
            scene = instantiate(scene_cfg)
            sim.reset()
            robot, contacts = scene["robot"], scene["contacts"]
            ids, names = robot.find_joints(JOINTS, preserve_order=True)
            if names != JOINTS or len(robot.joint_names) != 16:
                raise RuntimeError(f"관절 매핑 오류: {names}")
            body_names = sorted(robot.body_names)
            body_ids = [robot.body_names.index(name) for name in body_names]
            if sorted(contacts.body_names) != body_names:
                raise RuntimeError("접촉 센서가 모든 로봇 링크를 포함하지 않습니다.")
            sensor_ids = [contacts.body_names.index(name) for name in body_names]
            wheel_ids = [robot.body_names.index(f"{leg}_wheel") for leg in ("fl", "fr", "hl", "hr")]
            root = robot.data.default_root_pose.torch.clone()
            root[:, :3] += scene.env_origins
            robot.write_root_pose_to_sim_index(root_pose=root)
            robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=sim.device))
            robot.write_joint_position_to_sim_index(
                position=torch.as_tensor(target_q[:1], device=sim.device), joint_ids=ids
            )
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros((1, 16), device=sim.device), joint_ids=ids)
            scene.reset()
            sim.forward()
            scene.update(0.0)

            def read(value):
                return value.detach().cpu().numpy().copy()

            data = robot.data
            com = read(data.body_com_pose_b.torch[0, body_ids])
            raw_inertia = read(data.body_inertia.torch[0, body_ids]).reshape(len(body_names), 3, 3)
            arrays = {
                "target_q": target_q,
                "target_qd": target_qd,
                "initial_q": read(data.joint_pos.torch[0, ids]),
                "initial_qd": read(data.joint_vel.torch[0, ids]),
                "initial_root_pose": read(data.root_link_pose_w.torch[0]),
                "initial_root_velocity": read(data.root_link_vel_w.torch[0]),
                "mass": read(data.body_mass.torch[0, body_ids]),
                "inertia_link": inertia_in_link(raw_inertia, com, frame=contract["inertia_frame"]),
                "inertia_raw": raw_inertia,
                "com_pose": com,
                "com_position": com[:, :3],
                "leg_limits": read(data.joint_pos_limits.torch[0, ids[:12]]),
                "effort_limits": read(data.joint_effort_limits.torch[0, ids]),
                "velocity_limits": read(data.joint_vel_limits.torch[0, ids]),
                "armature": read(data.joint_armature.torch[0, ids]),
            }
            arrays.update(collect_steps(sim, scene, robot, contacts, ids, sensor_ids, wheel_ids, target_q, target_qd))
            arrays["time"] = (np.arange(STEPS) + 1) * DT
            collision_types = {}
            for prim in sim.stage.Traverse():
                if "/Robot/" in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI):
                    kind = prim.GetTypeName()
                    collision_types[kind] = collision_types.get(kind, 0) + 1
            runtime = runtime_probe(backend, sim.device)
            metadata = {
                "status": "completed",
                "backend": backend,
                "actual_backend_module": actual_module,
                "device": sim.device,
                "contract": contract,
                "joint_names": JOINTS,
                "body_names": body_names,
                "fingerprint": frozen,
                "runtime": runtime,
                "collision_types": collision_types,
                "physics_cfg": config_json(sim_cfg.physics.to_dict()),
                "robot_cfg": config_json(robot_cfg.to_dict()),
                "note": "현재 Isaac Lab 3.0의 동일 S10 모델을 비교합니다. Deep 2.3.2 전체 실행의 재현이 아닙니다. "
                "토크는 액추에이터 출력이며 엔진의 제약 반력·추가 클리핑 이후 실효 토크가 아닙니다. "
                "자동 리셋·정책·보상·지형 커리큘럼·외란 이벤트는 없습니다.",
            }
            if frozen != fingerprint(project, STAGE1_USD_PATH, shared):
                raise RuntimeError("기록 중 소스 또는 모델이 변경됐습니다.")
            save_record(output, arrays, metadata)
            # NaN·시간·명령·토크 경로 검사를 통과해야 worker가 성공 종료합니다.
            load_record(output)
        finally:
            sim_utils.SimulationContext.clear_instance()
