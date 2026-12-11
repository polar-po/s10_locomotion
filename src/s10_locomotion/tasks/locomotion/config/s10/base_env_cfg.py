"""S10 공통 물리·관측·행동 기반. 0단계 전용 보상 설정을 상속하지 않습니다."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

import s10_locomotion.tasks.locomotion.mdp as mdp
from s10_locomotion.assets.s10_cfg import DEEPROBOTICS_S10_CFG
from s10_locomotion.tasks.locomotion.velocity_env_cfg import ActionsCfg, LocomotionVelocityRoughEnvCfg


@configclass
class S10ActionsCfg(ActionsCfg):
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[""], scale=0.25, use_default_offset=True, clip=None, preserve_order=True
    )
    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=[""], scale=5.0, use_default_offset=True, clip=None, preserve_order=True
    )


@configclass
class S10BaseEnvCfg(LocomotionVelocityRoughEnvCfg):
    actions: S10ActionsCfg = S10ActionsCfg()
    base_link_name = "base_link"
    foot_link_name = ".*_wheel"
    leg_joint_names = [f"{leg}_{joint}_joint" for leg in ("fl", "fr", "hl", "hr") for joint in ("hipx", "hipy", "knee")]
    wheel_joint_names = [f"{leg}_wheel_joint" for leg in ("fl", "fr", "hl", "hr")]
    hipx_joint_names = [f"{leg}_hipx_joint" for leg in ("fl", "fr", "hl", "hr")]
    hipy_joint_names = [f"{leg}_hipy_joint" for leg in ("fl", "fr", "hl", "hr")]
    knee_joint_names = [f"{leg}_knee_joint" for leg in ("fl", "fr", "hl", "hr")]
    joint_names = leg_joint_names + wheel_joint_names

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = replace(DEEPROBOTICS_S10_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/base_link"
        self.scene.height_scanner_base.prim_path = self.scene.height_scanner.prim_path
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/.*"
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg("robot", joint_names=self.wheel_joint_names)
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None
        self.observations.policy.base_ang_vel.scale = 0.25
        self.observations.policy.joint_pos.scale = 1.0
        self.observations.policy.joint_vel.scale = 0.05
        self.actions.joint_pos.scale = {".*_hipx_joint": 0.125, "^(?!.*_hipx_joint).*": 0.25}
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_vel.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_pos.joint_names = self.leg_joint_names
        self.actions.joint_vel.joint_names = self.wheel_joint_names
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass.params["asset_cfg"].body_names = [f"^(?!.*{self.base_link_name}).*"]
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        material = self.events.randomize_rigid_body_material.params
        material.update(
            static_friction_range=[0.2, 1.2], dynamic_friction_range=[0.2, 1.2], restitution_range=[0.1, 0.15]
        )
