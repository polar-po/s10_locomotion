# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""Deep의 S10 설정. 원본 URDF에서 명시적으로 생성한 USD를 사용합니다."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from s10_locomotion.actuator.PDActuator import RandomPDActuatorCfg

from .paths import get_s10_usd_path

DEEPROBOTICS_S10_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=get_s10_usd_path(),
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=100.0,
            max_angular_velocity=70 / 3.14 * 180,
            max_depenetration_velocity=1.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
        fix_root_link=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={
            "[f,h]l_hipx.*": 0.1,
            "[f,h]r_hipx.*": -0.1,
            "f[l,r]_hipy_joint": -0.35,
            "h[l,r]_hipy_joint": 0.35,
            "f[l,r]_knee_joint": 0.65,
            "h[l,r]_knee_joint": -0.65,
            ".*wheel_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "joint": RandomPDActuatorCfg(
            joint_names_expr=[".*hipx_joint", ".*hipy_joint", ".*knee_joint"],
            actuator_effort_limit=50.0,
            joint_effort_limit=50.0,
            actuator_velocity_limit=25.76,
            joint_velocity_limit=1e7,
            stiffness=80.0,
            damping=2.0,
            friction=0.0,
            min_delay=0,
            max_delay=5,
            motor_strength=(0.8, 1.1),
            PD_random_range=(0.7, 1.1),
            pos_bias_range=(-0.1, 0.1),
            t_n_vel_range=(1 / 5, 1 / 2),
        ),
        "wheel": RandomPDActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            actuator_effort_limit=14.0,
            joint_effort_limit=14.0,
            actuator_velocity_limit=65.50,
            joint_velocity_limit=1e7,
            stiffness=0.0,
            damping=0.8,
            friction=0.0,
            min_delay=0,
            max_delay=3,
            motor_strength=(0.8, 1.1),
            PD_random_range=(0.7, 1.1),
            t_n_vel_range=(1 / 5, 1 / 2),
            armature=0.0005,
        ),
    },
)
