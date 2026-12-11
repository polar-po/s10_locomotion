"""설정과 원본 수식을 비교합니다. 환경·시뮬레이터를 생성하지 않습니다."""

import ast
import hashlib
import inspect
import json
import os
from pathlib import Path

import gymnasium as gym
import pytest

from isaaclab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg

import s10_locomotion.tasks  # noqa: F401
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg import S10Stage1DriveEnvCfg

ROOT = Path(__file__).resolve().parents[1]


def test_task_and_observation_action_contract():
    cfg = S10Stage1DriveEnvCfg()
    cfg.validate()
    assert gym.spec("Research-S10-Stage1-Drive").kwargs["default_agent"] == "rsl_rl"
    assert cfg.actions.joint_pos.joint_names == cfg.leg_joint_names
    assert cfg.actions.joint_vel.joint_names == cfg.wheel_joint_names
    assert len(cfg.leg_joint_names) == 12 and len(cfg.wheel_joint_names) == 4
    policy_terms = [k for k, v in vars(cfg.observations.policy).items() if isinstance(v, ObservationTermCfg)]
    assert policy_terms == [
        "base_ang_vel",
        "projected_gravity",
        "velocity_commands",
        "joint_pos",
        "joint_vel",
        "actions",
    ]
    assert cfg.observations.critic.base_lin_vel is not None
    assert cfg.observations.critic.height_scan is not None
    assert cfg.observations.policy.enable_corruption
    assert not cfg.observations.critic.enable_corruption
    assert cfg.sim.dt == 0.005 and cfg.decimation == 4
    assert cfg.scene.num_envs == 4096 and cfg.episode_length_s == 30.0
    assert cfg.sim.use_newton_actuators is False


def test_active_manager_terms_match_new_api_signatures():
    cfg = S10Stage1DriveEnvCfg()
    term_types = (EventTermCfg, RewardTermCfg, TerminationTermCfg, CurriculumTermCfg, ObservationTermCfg)
    for group in (
        cfg.events,
        cfg.rewards,
        cfg.terminations,
        cfg.curriculum,
        cfg.observations.policy,
        cfg.observations.critic,
    ):
        for term in vars(group).values():
            if not isinstance(term, term_types):
                continue
            is_class = inspect.isclass(term.func)
            function = term.func.__call__ if is_class else term.func
            args = [None] if is_class else []
            args.append(None)  # env
            if isinstance(term, (EventTermCfg, CurriculumTermCfg)):
                args.append(None)  # env_ids
            inspect.signature(function).bind(*args, **term.params)


class StripTorchView(ast.NodeTransformer):
    def visit_Attribute(self, node):
        node = self.generic_visit(node)
        return node.value if node.attr == "torch" else node


@pytest.mark.parametrize(
    "relative",
    [
        "tasks/locomotion/mdp/rewards.py",
        "tasks/locomotion/mdp/observations.py",
        "tasks/locomotion/mdp/curriculums.py",
    ],
)
def test_deep_equations_unchanged(relative):
    """.torch 접근·import·reset 호환성을 제외한 Deep 수식은 동일해야 합니다."""
    upstream = Path(os.environ.get("S10_UPSTREAM", ROOT.parent / "upstream" / "rl_training"))
    manifest = json.loads((ROOT / "docs/source_map.json").read_text())
    record = manifest["files"][relative]
    source = upstream / record["source"]
    if not source.is_file():
        pytest.skip("원본 비교에는 고정 commit checkout 또는 S10_UPSTREAM이 필요합니다.")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == record["upstream_sha256"]
    original = ast.parse(source.read_text())
    port = StripTorchView().visit(ast.parse((ROOT / "src/s10_locomotion" / relative).read_text()))
    for tree in (original, port):
        tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        if relative == "tasks/locomotion/mdp/rewards.py":
            # 이식으로 바꾼 reset만 별도 동작 테스트로 검증합니다.
            # __call__의 보상 수식과 나머지 클래스 구현은 계속 비교합니다.
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "RotationGaitSymmetry":
                    node.body = [n for n in node.body if not (isinstance(n, ast.FunctionDef) and n.name == "reset")]
    assert ast.dump(original, include_attributes=False) == ast.dump(port, include_attributes=False)
