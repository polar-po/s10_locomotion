"""정책 없이 S10 세 자세 또는 로봇 없는 v10 지형을 Newton 창에 표시합니다."""

import argparse
import time


def parse_args():
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        default="poses",
        choices=("poses", "terrain", "training_terrain"),
        help="세 자세 / 작은 재생 지형만 / 전체 학습 지형만",
    )
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.visualizer is None:
        args.visualizer = ["newton_gl"]
    return args


def scene_config(mode):
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.terrains import TerrainImporterCfg

    from isaaclab_tasks.utils import resolve_task_config

    import s10_locomotion.tasks  # noqa: F401
    from s10_locomotion.playback_terrain import configure_compact_terrain

    cfg, _ = resolve_task_config("Research-S10-Stage1V10-Drive-Teacher", "rsl_rl_cfg_entry_point", overrides=())
    scene_cfg = InteractiveSceneCfg(num_envs=3 if mode == "poses" else 1, env_spacing=2.5)
    if mode == "poses":
        scene_cfg.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
            physics_material=cfg.scene.terrain.physics_material,
        )
        scene_cfg.robot = cfg.scene.robot
        # 학습 이벤트 없이 명목 PD를 표시합니다. 게인·출력 제한은 그대로입니다.
        for actuator in scene_cfg.robot.actuators.values():
            actuator.motor_strength = actuator.PD_random_range = (1.0, 1.0)
            actuator.pos_bias_range = (0.0, 0.0)
            actuator.t_n_vel_range = (0.35, 0.35)
            actuator.min_delay = actuator.max_delay = 0
    else:
        if mode == "terrain":
            configure_compact_terrain(cfg)
        scene_cfg.terrain = cfg.scene.terrain
        scene_cfg.terrain.debug_vis = False
    scene_cfg.sky_light = cfg.scene.sky_light
    scene_cfg.validate()
    # launch_simulation must see the CLI visualizer and the scene assets together.
    cfg.scene = scene_cfg
    return cfg


def show_poses(sim, scene):
    import torch

    robot = scene["robot"]
    root = robot.data.default_root_pose.torch.clone()
    # 기존 자세 비교에서 사용한 바퀴가 지면에 닿는 root 높이입니다.
    root[:, :3] = root.new_tensor([[-1.2, 0.0, 0.441], [0.0, 0.0, 0.3969297223], [1.2, 0.0, 0.43]])
    q = robot.data.default_joint_pos.torch.clone()
    q[0].zero_()
    dq = torch.zeros_like(q)
    root_vel = torch.zeros_like(robot.data.default_root_vel.torch)
    fixed_ids = torch.tensor([0, 1], dtype=torch.long, device=robot.device)

    def write_state(ids=None):
        rows = slice(None) if ids is None else ids
        robot.write_root_pose_to_sim_index(root_pose=root[rows], env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=root_vel[rows], env_ids=ids)
        robot.write_joint_position_to_sim_index(position=q[rows], env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=dq[rows], env_ids=ids)

    write_state()
    scene.reset()
    sim.forward()
    scene.update(0.0)
    sim.set_camera_view(eye=(2.5, -4.5, 1.8), target=(0.0, 0.0, 0.3))
    print("x=-1.2: 관절 000 고정 / x=0: 기본자세 고정 / x=+1.2: 기본자세 PD · 중력/접촉 적용")
    dt = sim.get_physics_dt()
    while sim.is_running():
        started = time.perf_counter()
        for _ in range(4):
            robot.actuators.target_command.set_position_index(value=q)
            robot.actuators.target_command.set_velocity_index(value=dq)
            scene.write_data_to_sim()
            sim.step(render=False)
            # 비교 모델 두 대는 매 물리 스텝 상태를 복원한 뒤 렌더링합니다.
            write_state(fixed_ids)
            sim.forward()
            scene.update(dt)
        sim.render()
        time.sleep(max(0.0, 4 * dt - (time.perf_counter() - started)))


def show_terrain(sim, mode):
    eye = (45.0, 60.0, 45.0) if mode == "terrain" else (420.0, 320.0, 320.0)
    sim.set_camera_view(eye=eye, target=(0.0, 0.0, 0.0))
    print("로봇 없이 지형만 표시합니다. 물리 시간은 진행하지 않습니다.")
    while sim.is_running():
        sim.render()
        time.sleep(1 / 60)


def main():
    args = parse_args()
    cfg = scene_config(args.mode)
    from isaaclab.app import launch_simulation

    with launch_simulation(cfg, args):
        import torch

        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        sim = SimulationContext(cfg.sim)
        scene = InteractiveScene(cfg.scene)
        sim.reset()
        try:
            with torch.inference_mode():
                if args.mode == "poses":
                    show_poses(sim, scene)
                else:
                    show_terrain(sim, args.mode)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
