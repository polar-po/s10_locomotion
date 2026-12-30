"""S10 학습·재생 runner와 체크포인트 저장/복원·교사 초기화."""

import hashlib
import json
import math
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils import to_dict

from s10_locomotion.stage1_gate import validate_gate_report

PROGRESS_FIELDS = ("progress", "yaw_progress", "disturbance_progress", "transition_progress")
WINDOW_FIELDS = ("window", "last_window", "advanced_window", "last_advanced")


def reward_contract(env):
    """새 학습 비교군의 보상 설정을 resume 때 섞지 않기 위한 지문입니다."""
    payload = json.dumps(env.cfg.rewards.to_dict(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def curriculum_state(env):
    term = env.command_manager.get_term("base_velocity")
    terrain = env.scene.terrain
    state = {
        "revision": env.cfg.stage1_revision,
        "velocity_source": getattr(env.cfg, "velocity_source", "none"),
        "velocity_history_length": getattr(env.cfg, "velocity_history_length", 0),
        "walking": term.cfg.walking,
        "initial_ranges": term.initial.detach().cpu().clone(),
        "final_ranges": term.final.detach().cpu().clone(),
        "progress": {name: float(getattr(term, name)) for name in PROGRESS_FIELDS},
        "windows": {name: getattr(term, name).detach().cpu().clone() for name in WINDOW_FIELDS},
        "bad_windows": list(term.bad_windows),
        "terrain_levels": terrain.terrain_levels.detach().cpu().clone(),
        "terrain_types": terrain.terrain_types.detach().cpu().clone(),
        "terrain_size": tuple(terrain.cfg.terrain_generator.size),
    }
    if env.cfg.stage1_revision in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16):
        state["learning_role"] = env.cfg.learning_role
        state["task_sampler"] = term.sampler.state_dict()
    if env.cfg.stage1_revision in (15, 16):
        state["reward_contract"] = reward_contract(env)
    return state


def validate_curriculum_state(env, state):
    term = env.command_manager.get_term("base_velocity")
    if not isinstance(state, dict) or state.get("revision") != env.cfg.stage1_revision:
        raise ValueError("같은 설계 버전의 커리큘럼이 포함된 체크포인트만 이어 학습할 수 있습니다.")
    if state["walking"] != term.cfg.walking:
        raise ValueError("주행/보행 체크포인트를 서로 이어 학습할 수 없습니다.")
    if env.cfg.stage1_revision >= 7:
        for name in ("velocity_source", "velocity_history_length"):
            if state.get(name) != getattr(env.cfg, name):
                raise ValueError("추정/Oracle 종류 또는 히스토리 길이가 다른 체크포인트입니다.")
    if (
        env.cfg.stage1_revision in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16)
        and state.get("learning_role") != env.cfg.learning_role
    ):
        raise ValueError("교사/학생 체크포인트의 역할이 다릅니다.")
    for field in PROGRESS_FIELDS:
        value = state["progress"][field]
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"손상된 커리큘럼 진행도: {field}")
    for saved, actual in (("initial_ranges", term.initial), ("final_ranges", term.final)):
        if not torch.equal(state[saved].cpu(), actual.detach().cpu()):
            raise ValueError("저장된 속도 범위와 현재 task의 속도 범위가 다릅니다.")


def restore_progress(env, state):
    validate_curriculum_state(env, state)
    term = env.command_manager.get_term("base_velocity")
    for name, value in state["progress"].items():
        if name in PROGRESS_FIELDS:
            setattr(term, name, float(value))
    if env.cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16):
        from s10_locomotion.task_curriculum import build_tasks

        groups = tuple(dict.fromkeys(t.group for t in build_tasks(term.cfg.walking)))
        sampler = state.get("task_sampler", {})
        speed, terrain = sampler.get("speed_stage"), sampler.get("terrain_stage")
        stages = term.cfg.capability["stages"]
        if any(not isinstance(value, torch.Tensor) or value.shape != (len(groups),) for value in (speed, terrain)):
            raise ValueError(f"명령 종류별 v{env.cfg.stage1_revision} 상한 정보가 없습니다.")
        if speed.dtype != torch.long or terrain.dtype != torch.long or (speed < 0).any() or (speed > stages).any():
            raise ValueError(f"명령 종류별 v{env.cfg.stage1_revision} 상한 정보가 잘못되었습니다.")
        if (terrain < 0).any() or (env.cfg.stage1_revision not in (12, 13, 14, 15, 16) and (terrain > speed).any()):
            raise ValueError(f"v{env.cfg.stage1_revision} 지형 난도 정보가 잘못되었습니다.")
        if env.cfg.stage1_revision in (12, 13, 14, 15, 16):
            by_terrain = sampler.get("terrain_stages")
            if (
                not isinstance(by_terrain, torch.Tensor)
                or by_terrain.shape != (len(groups), 4)
                or by_terrain.dtype != torch.long
                or (by_terrain < 0).any()
                or (by_terrain >= len(term.cfg.capability["terrain_levels"])).any()
                or by_terrain[:, 0].any()
                or not torch.equal(terrain, by_terrain.amax(1))
            ):
                raise ValueError(f"v{env.cfg.stage1_revision} 지형 종류별 상한 정보가 잘못되었습니다.")
            if hasattr(term, "sampler"):
                term.sampler.terrain_stages.copy_(by_terrain.to(env.device))
        term.keyboard_speed_stages = dict(zip(groups, speed.tolist(), strict=True))
        if hasattr(term, "sampler"):
            term.sampler.speed_stage.copy_(speed.to(env.device))
            term.sampler.terrain_stage.copy_(terrain.to(env.device))
        if env.cfg.stage1_revision in (10, 101, 11, 12, 13, 14, 15, 16):
            transition = sampler.get("transition_stage")
            if (
                not isinstance(transition, torch.Tensor)
                or transition.shape != speed.shape
                or transition.dtype != torch.long
                or (transition < 0).any()
                or (transition > speed).any()
                or (
                    env.cfg.stage1_revision in (12, 13, 14, 15, 16)
                    and (transition > term.cfg.transitions["stages"]).any()
                )
            ):
                raise ValueError("명령 종류별 v10 전환 난도 정보가 잘못되었습니다.")
            if hasattr(term, "sampler") and hasattr(term.sampler, "transition_stage"):
                term.sampler.transition_stage.copy_(transition.to(env.device))


class S10OnPolicyRunner(OnPolicyRunner):
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        from s10_locomotion.experiment_reports import training_report_session

        with training_report_session(self, num_learning_iterations):
            return super().learn(num_learning_iterations, init_at_random_ep_len=init_at_random_ep_len)

    def save(self, path, infos=None):
        infos = dict(infos or {})
        infos["s10_curriculum"] = curriculum_state(self.env.unwrapped)
        if hasattr(self, "actor_initialization"):
            infos["s10_actor_initialization"] = self.actor_initialization
        super().save(path, infos)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        if getattr(self, "_actor_initialized_for_new_training", False):
            raise ValueError("Actor 초기화와 체크포인트 resume은 동시에 사용할 수 없습니다.")
        # 물리/옵티마이저를 바꾸기 전에 설계와 지형 호환성을 먼저 확인합니다.
        saved = torch.load(path, weights_only=False, map_location="cpu")
        state = (saved.get("infos") or {}).get("s10_curriculum")
        env = self.env.unwrapped
        validate_curriculum_state(env, state)
        if env.cfg.stage1_revision in (15, 16) and state.get("reward_contract") != reward_contract(env):
            raise ValueError("v15 보상 설정이 다른 체크포인트입니다. 비교군은 처음부터 별도로 학습하세요.")
        terrain = env.scene.terrain
        if state["terrain_levels"].shape != terrain.terrain_levels.shape:
            raise ValueError("이어 학습은 저장 당시와 같은 병렬 환경 수를 사용하세요.")
        generator = terrain.cfg.terrain_generator
        if tuple(generator.size) != tuple(state["terrain_size"]):
            raise ValueError("이어 학습 지형 타일 크기가 다릅니다.")
        levels, types = state["terrain_levels"], state["terrain_types"]
        if not ((levels >= 0) & (levels < generator.num_rows)).all():
            raise ValueError("저장된 지형 레벨 범위가 잘못되었습니다.")
        if not ((types >= 0) & (types < generator.num_cols)).all():
            raise ValueError("저장된 지형 종류 범위가 잘못되었습니다.")
        if env.cfg.stage1_revision in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16):
            env.command_manager.get_term("base_velocity").sampler.validate_state_dict(state.get("task_sampler"))
        infos = super().load(path, load_cfg, strict, map_location)
        if (infos or {}).get("s10_actor_initialization"):
            self.actor_initialization = infos["s10_actor_initialization"]
        restore_progress(env, state)
        term = env.command_manager.get_term("base_velocity")
        for name in WINDOW_FIELDS:
            getattr(term, name).copy_(state["windows"][name].to(env.device))
        term.bad_windows = list(state["bad_windows"])
        if env.cfg.stage1_revision in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16):
            term.sampler.load_state_dict(state["task_sampler"])
        terrain.terrain_levels.copy_(levels.to(env.device))
        terrain.terrain_types.copy_(types.to(env.device))
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        # 물리 상태 자체는 복원하지 않습니다. 복원한 지형 위에서 새 에피소드를 시작합니다.
        if env.cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16):
            env.episode_length_buf.zero_()  # 생성 중의 미완료 에피소드를 실패 통계에 넣지 않습니다.
        self.env.reset()
        print(f"S10 v{env.cfg.stage1_revision}: 커리큘럼·지형 복원. 물리 에피소드는 새로 시작합니다.")
        return infos


def initialize_walking_actor(runner, checkpoint):
    """v5 Walk Actor만 초기값으로 복사합니다. resume·Critic·optimizer 복원이 아닙니다."""
    env = runner.env.unwrapped
    if env.cfg.stage1_revision != 6 or not env.cfg.commands.base_velocity.walking:
        raise ValueError("Actor 초기화는 행동 의미가 같은 v5 Walk → v6 Walk만 지원합니다.")
    path = Path(checkpoint).expanduser().resolve()
    saved = torch.load(path, weights_only=True, map_location="cpu")
    state = (saved.get("infos") or {}).get("s10_curriculum", {})
    if state.get("revision") != 5 or state.get("walking") is not True:
        raise ValueError("초기 Actor는 커리큘럼 정보가 포함된 v5 Walk 체크포인트여야 합니다.")
    actor = runner.alg.get_policy()
    current = actor.state_dict()
    weights = saved["actor_state_dict"]
    if weights.keys() != current.keys() or any(weights[k].shape != v.shape for k, v in current.items()):
        raise ValueError("Actor의 관측·행동·네트워크 구조가 다릅니다.")
    if any(not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("초기 Actor에 유한하지 않은 값이 있습니다.")
    actor.load_state_dict(weights, strict=True)
    runner._actor_initialized_for_new_training = True
    runner.actor_initialization = {
        "checkpoint": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_iteration": int(saved["iter"]),
        "source_revision": 5,
        "actor_only": True,
    }
    print("v5 Walk Actor 초기화 완료. Critic·optimizer·iteration·커리큘럼은 새 상태입니다.")


def initialize_v10_1_teacher(runner, checkpoint):
    """같은 모드 v10 Teacher의 Actor/Critic/분포와 숙달 단계만 이전합니다."""
    return _initialize_posture_teacher(runner, checkpoint, target_revision=101, source_revisions=(10,), label="v10_1")


def initialize_v11_teacher(runner, checkpoint):
    """같은 모드 v10/v10_1 Teacher에서 v11 새 실험을 초기화합니다."""
    return _initialize_posture_teacher(runner, checkpoint, target_revision=11, source_revisions=(10, 101), label="v11")


def _initialize_posture_teacher(runner, checkpoint, *, target_revision, source_revisions, label):
    env = runner.env.unwrapped
    if env.cfg.stage1_revision != target_revision or env.cfg.learning_role != "teacher":
        raise ValueError(f"{label} Teacher 전용 초기화입니다.")
    path = Path(checkpoint).expanduser().resolve(strict=True)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    source = (saved.get("infos") or {}).get("s10_curriculum")
    if (
        not isinstance(source, dict)
        or source.get("revision") not in source_revisions
        or source.get("learning_role") != "teacher"
    ):
        raise ValueError(f"{label} 초기화에는 같은 모드의 지원되는 이전 Teacher 체크포인트가 필요합니다.")
    # 동일한 v10 관측/행동 계약을 확인하되 원본 체크포인트는 변경하지 않습니다.
    state = dict(source, revision=target_revision)
    validate_curriculum_state(env, state)
    term = env.command_manager.get_term("base_velocity")
    fresh = term.sampler.state_dict()
    for name in ("speed_stage", "terrain_stage", "transition_stage"):
        fresh[name] = source["task_sampler"][name]
    term.sampler.validate_state_dict(fresh)
    models = (
        (runner.alg.get_policy(), "actor_state_dict"),
        (runner.alg.critic, "critic_state_dict"),
    )
    for model, name in models:
        current, weights = model.state_dict(), saved[name]
        if weights.keys() != current.keys() or any(
            weights[k].shape != v.shape or weights[k].dtype != v.dtype for k, v in current.items()
        ):
            raise ValueError(f"호환되지 않는 {name}: 관측/행동/분포 구조를 확인하세요.")
        if any(not torch.isfinite(value).all() for value in weights.values()):
            raise ValueError(f"{name}에 NaN/Inf가 있습니다.")
    # optimizer/iteration/RND는 로드하지 않습니다. 분포는 Actor state_dict에 포함됩니다.
    for model, name in models:
        model.load_state_dict(saved[name], strict=True)
        if any(not torch.equal(v.detach().cpu(), saved[name][k]) for k, v in model.state_dict().items()):
            raise RuntimeError(f"{name} 복원이 일치하지 않습니다.")
    term.sampler.load_state_dict(fresh)
    restore_progress(env, state)
    runner.current_learning_iteration = 0
    runner._actor_initialized_for_new_training = True
    runner.actor_initialization = {
        "checkpoint": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_iteration": int(saved["iter"]),
        "source_revision": source["revision"],
        "target_revision": target_revision,
        "actor_only": False,
        "critic_restored": True,
        "optimizer_restored": False,
        "mastery_stages_restored": True,
    }
    # 새로운 평가 창/LP 통계에서 시작하며 미완료 초기 에피소드는 점수에 넣지 않습니다.
    env.episode_length_buf.zero_()
    runner.env.reset()
    print(f"{label}: 이전 Actor/Critic/분포 및 숙달 단계 복원. optimizer/iteration/평가 통계는 새 상태입니다.")


def create_training_runner(env, agent_cfg, log_dir=None):
    from isaaclab_rl.rsl_rl import create_rsl_rl_runner

    if getattr(env.unwrapped.cfg, "stage1_revision", None) in (17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
        from s10_locomotion.baseline_runner import SensorHistoryRunner

        source = getattr(agent_cfg, "initial_v19_checkpoint", None)
        if source and agent_cfg.resume:
            raise ValueError("Choose V19 checkpoint initialization or resume.")
        runner = SensorHistoryRunner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
        if source:
            runner.initialize_v19(source)
        return runner
    if getattr(env.unwrapped.cfg, "stage1_revision", None) in (14, 15, 16):
        if getattr(agent_cfg, "finetune_checkpoint", None) or getattr(agent_cfg, "actor_initial_checkpoint", None):
            raise ValueError("v14/v15는 새 추정 Actor로 처음부터 학습합니다. 이전 모델 초기화를 제거하세요.")
        runner = SensorTrainingRunner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
        runner.alg.velocity_context_provider = env.unwrapped.command_manager.get_term("base_velocity").estimator_context
        from s10_locomotion.training_logging import configure_training_console

        configure_training_console(runner.logger, revision=env.unwrapped.cfg.stage1_revision)
        return runner
    if getattr(env.unwrapped.cfg, "stage1_revision", None) in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16):
        if env.unwrapped.cfg.stage1_revision in (12, 13, 14, 15, 16) and getattr(
            agent_cfg, "finetune_checkpoint", None
        ):
            raise ValueError(
                f"v{env.unwrapped.cfg.stage1_revision}는 처음부터 학습합니다. "
                "이전 버전 finetune_checkpoint를 제거하세요."
            )
        # v11은 기본 랜덤 초기화입니다. 명시적으로 이전 교사를 지정한 경우에만
        # 미세조정 학습률과 모델 이전을 선택합니다. 실제 값은 agent.yaml에도 저장됩니다.
        if (
            env.unwrapped.cfg.stage1_revision == 11
            and env.unwrapped.cfg.learning_role == "teacher"
            and getattr(agent_cfg, "finetune_checkpoint", None)
        ):
            if agent_cfg.resume:
                raise ValueError("이전 버전 초기화와 같은 버전 resume은 동시에 사용할 수 없습니다.")
            agent_cfg.algorithm.learning_rate = agent_cfg.finetune_learning_rate
        runner = V8TrainingRunner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
        if env.unwrapped.cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16):
            from s10_locomotion.training_logging import configure_training_console

            configure_training_console(runner.logger, revision=env.unwrapped.cfg.stage1_revision)
        if env.unwrapped.cfg.stage1_revision in (101, 11) and env.unwrapped.cfg.learning_role == "teacher":
            revision = env.unwrapped.cfg.stage1_revision
            label = "v10_1" if revision == 101 else "v11"
            checkpoint = getattr(agent_cfg, "finetune_checkpoint", None)
            if checkpoint and agent_cfg.resume:
                raise ValueError("이전 버전 초기화와 같은 버전 resume은 동시에 사용할 수 없습니다.")
            if checkpoint:
                initialize = initialize_v10_1_teacher if revision == 101 else initialize_v11_teacher
                initialize(runner, checkpoint)
            elif revision == 101 and not agent_cfg.resume:
                raise ValueError(f"{label} Teacher에는 agent.finetune_checkpoint=/경로/model.pt가 필요합니다.")
        return runner
    if getattr(env.unwrapped.cfg, "stage1_revision", None) in (5, 6, 7):
        initial_actor = getattr(agent_cfg, "actor_initial_checkpoint", None)
        if initial_actor and agent_cfg.resume:
            raise ValueError("Actor 초기화와 resume은 동시에 사용할 수 없습니다.")
        runner = S10OnPolicyRunner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
        if initial_actor:
            initialize_walking_actor(runner, initial_actor)
        return runner
    return create_rsl_rl_runner(env, agent_cfg, log_dir)


class SensorTrainingRunner(S10OnPolicyRunner):
    """교사·학생 초기화와 분리된 직접 PPO. 같은 설계 버전의 체크포인트만 resume합니다."""

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location)
        self.current_learning_iteration += 1
        return infos

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if init_at_random_ep_len:
            raise ValueError("커리큘럼은 완전한 에피소드로 평가합니다. init_at_random_ep_len=False를 사용하세요.")
        return super().learn(num_learning_iterations, init_at_random_ep_len=False)


def install_training_runner():
    # 공식 CLI의 생성 함수만 현재 Python 프로세스에서 연결합니다.
    # runner의 rollout/분산 루프는 유지합니다. v7은 cfg에서 속도 MSE 확장 알고리즘을 선택합니다.
    from isaaclab_rl.entrypoints.backends import train_rsl_rl

    train_rsl_rl.create_rsl_rl_runner = create_training_runner


class S10PlaybackRunner(OnPolicyRunner):
    """v7 추론은 계약만 확인합니다. 학습용 지형/optimizer/iteration은 복원하지 않습니다."""

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        saved = torch.load(path, weights_only=False, map_location="cpu")
        validate_curriculum_state(self.env.unwrapped, (saved.get("infos") or {}).get("s10_curriculum"))
        actor_cfg = {"actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False}
        return super().load(path, actor_cfg, strict, map_location)


def create_playback_runner(env, agent_cfg, log_dir=None):
    from isaaclab_rl.rsl_rl import create_rsl_rl_runner

    if getattr(env.unwrapped.cfg, "stage1_revision", None) in (17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
        from s10_locomotion.baseline_runner import SensorHistoryPlaybackRunner

        return SensorHistoryPlaybackRunner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
    if getattr(env.unwrapped.cfg, "stage1_revision", None) in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16):
        return V8PlaybackRunner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
    if getattr(env.unwrapped.cfg, "stage1_revision", None) == 7:
        return S10PlaybackRunner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
    return create_rsl_rl_runner(env, agent_cfg, log_dir)


def install_playback_runner():
    from isaaclab_rl.entrypoints.backends import play_rsl_rl

    play_rsl_rl.create_rsl_rl_runner = create_playback_runner


def validate_teacher_source(saved, env_cfg):
    state = (saved.get("infos") or {}).get("s10_curriculum", {})
    if (
        state.get("revision") != env_cfg.stage1_revision
        or state.get("learning_role") != "teacher"
        or "actor_state_dict" not in saved
    ):
        raise ValueError("학생 초기화에는 같은 버전의 교사 PPO 체크포인트가 필요합니다.")
    if state.get("walking") != env_cfg.commands.base_velocity.walking:
        raise ValueError("주행/보행 교사를 서로 바꿔 사용할 수 없습니다.")
    command = env_cfg.commands.base_velocity
    expected = torch.tensor([command.ranges.lin_vel_x, command.ranges.lin_vel_y, command.ranges.ang_vel_z])
    if not torch.equal(state["final_ranges"].cpu(), expected):
        raise ValueError("교사와 학생의 목표 속도 범위가 다릅니다.")
    if any(not torch.isfinite(value).all() for value in saved["actor_state_dict"].values()):
        raise ValueError("교사 가중치에 NaN/Inf가 있습니다.")
    return state


def validate_teacher_gate(checkpoint, gate_path, walking, revision=8):
    if not gate_path:
        raise ValueError("교사 성능 확인 후 agent.teacher_gate=/절대경로/gate.json을 지정하세요.")
    report = json.loads(Path(gate_path).expanduser().read_text())
    validate_gate_report(report, walking, "teacher", revision=revision)
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if report.get("checkpoint_sha256") != digest:
        raise ValueError("같은 체크포인트·주행/보행의 동일 버전 완료 평가를 통과한 gate.json이 필요합니다.")
    return {"checkpoint_sha256": digest, "gate": str(Path(gate_path).expanduser().resolve())}


def v19_training_args(argv):
    """Resolve training-only defaults before Isaac Lab writes the actual Hydra configs."""
    import argparse

    from s10_locomotion.baseline_runner import V19_DECELERATION_SCALE, V19_TRANSFER_LR

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--task")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume_optimizer_state", action=argparse.BooleanOptionalAction, default=True)
    args, extra = parser.parse_known_args(argv)
    result = list(argv)
    if (
        args.task
        not in (
            "Research-S10-Stage1V19-Drive",
            "Research-S10-Stage1V20-Drive",
            "Research-S10-Stage1V21-Drive",
            "Research-S10-Stage1V22-Drive",
            "Research-S10-Stage1V23-Drive",
            "Research-S10-Stage1V24-Drive",
            "Research-S10-Stage1V25-Drive",
            "Research-S10-Stage1V25-Walk",
            "Research-S10-Stage1V26-Drive",
            "Research-S10-Stage1V26-Walk",
            "Research-S10-Stage1V27-Walk",
            "Research-S10-Stage1V28-Walk",
            "Research-S10-Stage2V1-Unified",
            "Research-S10-Stage2V3-Unified",
        )
        or "--help" in argv
    ):
        return result
    overrides = dict(item.split("=", 1) for item in extra if "=" in item)
    for key, value in overrides.items():
        if key.lstrip("+") in ("env.stage1_revision", "env.stage2_revision") and (
            args.task.startswith("Research-S10-Stage2") or key.lstrip("+") == "env.stage2_revision"
        ):
            raise ValueError("Select Stage2 with the matching --task, without revision overrides.")
        if key.lstrip("+") == "env.stage1_revision" and (args.task == "Research-S10-Stage1V28-Walk" or value == "28"):
            raise ValueError("Select V28 with --task Research-S10-Stage1V28-Walk, without env.stage1_revision.")
    source = overrides.get("agent.initial_v19_checkpoint") not in (None, "", "null")
    if args.task in (
        "Research-S10-Stage1V20-Drive",
        "Research-S10-Stage1V21-Drive",
        "Research-S10-Stage1V22-Drive",
        "Research-S10-Stage1V23-Drive",
        "Research-S10-Stage1V24-Drive",
        "Research-S10-Stage1V25-Drive",
        "Research-S10-Stage1V25-Walk",
        "Research-S10-Stage1V26-Drive",
        "Research-S10-Stage1V26-Walk",
        "Research-S10-Stage1V27-Walk",
        "Research-S10-Stage1V28-Walk",
        "Research-S10-Stage2V1-Unified",
        "Research-S10-Stage2V3-Unified",
    ):
        version = args.task.split("-")[2].removeprefix("Stage1")
        if source:
            raise ValueError(f"{version} requires a fresh policy or a matching {version} resume checkpoint.")
        if overrides.get("env.balanced_training", "true").lower() != "true":
            raise ValueError(f"{version} training requires the balanced stop scenarios.")
    if source and (args.checkpoint or overrides.get("agent.resume", "").lower() == "true"):
        raise ValueError("Choose agent.initial_v19_checkpoint or --checkpoint, never both.")
    if args.checkpoint and args.resume_optimizer_state and "agent.algorithm.learning_rate" in overrides:
        raise ValueError("Resume restores the optimizer LR. Omit the LR override or pass --no-resume_optimizer_state.")
    if "env.balanced_training" not in overrides:
        result.append("env.balanced_training=true")
    if (
        overrides.get("env.balanced_training", "true").lower() == "true"
        and "env.deceleration_noise_scale" not in overrides
    ):
        result.append(f"env.deceleration_noise_scale={V19_DECELERATION_SCALE}")
    if (
        source or (args.checkpoint and not args.resume_optimizer_state)
    ) and "agent.algorithm.learning_rate" not in overrides:
        result.append(f"agent.algorithm.learning_rate={V19_TRANSFER_LR:.8f}")
    return result


def preflight_student_training(argv):
    """학생 입력 실수는 simulator를 띄우기 전에 보고합니다. 학습/정책을 실행하지 않습니다."""
    import argparse

    import yaml

    if "--help" in argv or "-h" in argv:
        return
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--task")
    parser.add_argument("--checkpoint")
    args, remaining = parser.parse_known_args(argv)
    if (
        not args.task
        or not args.task.startswith(
            (
                "Research-S10-Stage1V8-",
                "Research-S10-Stage1V9-",
                "Research-S10-Stage1V10-",
                "Research-S10-Stage1V10_1-",
                "Research-S10-Stage1V11-",
                "Research-S10-Stage1V12-",
                "Research-S10-Stage1V13-",
            )
        )
        or not args.task.endswith("-Student")
    ):
        return
    if not args.checkpoint or not Path(args.checkpoint).expanduser().is_file():
        raise ValueError("교사-학생 방식의 학생 학습에는 --checkpoint로 교사 또는 학생의 로컬 .pt 파일을 지정하세요.")
    saved = torch.load(Path(args.checkpoint).expanduser(), weights_only=False, map_location="cpu")
    state = (saved.get("infos") or {}).get("s10_curriculum", {})
    walking = "-Walk-" in args.task
    revision = int(args.task.split("Stage1V", 1)[1].split("-", 1)[0])
    if state.get("revision") != revision or state.get("walking") != walking:
        raise ValueError("현재 학생 Task와 같은 주행/보행의 동일 버전 체크포인트가 필요합니다.")
    if state.get("learning_role") == "teacher":
        values = [
            yaml.safe_load(token.split("=", 1)[1]) for token in remaining if token.startswith("agent.teacher_gate=")
        ]
        validate_teacher_gate(args.checkpoint, values[-1] if values else None, walking, revision)
    elif state.get("learning_role") != "student":
        raise ValueError("같은 버전의 교사/학생 역할 정보가 없는 체크포인트입니다.")


class V8TrainingRunner(S10OnPolicyRunner):
    def load(self, path, load_cfg=None, strict=True, map_location=None):
        saved = torch.load(path, weights_only=False, map_location="cpu")
        state = (saved.get("infos") or {}).get("s10_curriculum", {})
        cfg = self.env.unwrapped.cfg
        if cfg.learning_role == "student" and state.get("learning_role") == "teacher":
            validate_teacher_source(saved, cfg)
            if load_cfg is not None and (load_cfg.get("student") or load_cfg.get("optimizer")):
                raise ValueError("교사 초기화에 학생/optimizer 복원을 요청할 수 없습니다.")
            provenance = validate_teacher_gate(
                path, self.cfg.get("teacher_gate"), cfg.commands.base_velocity.walking, cfg.stage1_revision
            )
            infos = OnPolicyRunner.load(self, path, {"teacher": True, "iteration": False}, strict, map_location)
            self.teacher_provenance = provenance
            self.current_learning_iteration = 0
            return infos
        infos = super().load(path, load_cfg, strict, map_location)
        self.teacher_provenance = (infos or {}).get("s10_teacher_provenance")
        self.current_learning_iteration += 1
        return infos

    def save(self, path, infos=None):
        infos = dict(infos or {})
        if getattr(self, "teacher_provenance", None):
            infos["s10_teacher_provenance"] = self.teacher_provenance
        super().save(path, infos)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.env.unwrapped.cfg.learning_role == "student" and not self.alg.teacher_loaded:
            raise ValueError("학생 학습 전에 --checkpoint로 같은 버전의 교사를 지정하세요.")
        if init_at_random_ep_len:
            raise ValueError(
                "교사-학생 과제 성능은 완전한 에피소드에서 측정합니다. init_at_random_ep_len=False를 사용하세요."
            )
        return super().learn(num_learning_iterations, init_at_random_ep_len=False)


class V8PlaybackRunner(OnPolicyRunner):
    def load(self, path, load_cfg=None, strict=True, map_location=None):
        saved = torch.load(path, weights_only=False, map_location="cpu")
        validate_curriculum_state(self.env.unwrapped, (saved.get("infos") or {}).get("s10_curriculum"))
        if self.env.unwrapped.cfg.learning_role == "student":
            selected = {"student": True, "teacher": True, "optimizer": False, "iteration": False}
        else:
            selected = {"actor": True, "critic": False, "optimizer": False, "iteration": False}
        infos = super().load(path, selected, strict, map_location)
        env = self.env.unwrapped
        if env.cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16):
            restore_progress(env, (saved.get("infos") or {})["s10_curriculum"])
            term = env.command_manager.get_term("base_velocity")
            if hasattr(term, "sampler"):
                # 자동 재생도 저장된 명령/지형 상한을 사용하고, 재생 중 승급하지 않습니다.
                term.cfg.curriculum_enabled = False
                term.assign_tasks(torch.arange(env.num_envs, device=env.device))
                env.episode_length_buf.zero_()
                self.env.reset()
        return infos
