"""Independent supervised learners and frozen evaluation on read-only locomotion policies."""

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .collect import atomic_text
from .data import make_data, read_manifest, window
from .learn import (
    CONTACT_MODELS,
    EXTENDED_MODELS,
    LOCAL_MODELS,
    MODELS,
    evaluate,
    forward_us,
    model_input,
    network,
    objective,
    predict,
    validation_error,
)
from .online_scene import CAPTURE_STEPS, ROUND_STEPS, bank, configure, split_size
from .online_stream import HISTORY, STEPS, Capture, Stream, Windows, block, check_labels, gaps
from .report import comparison


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def snapshot(path, model):
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj["model"] != model or obj["history"] != HISTORY:
        raise ValueError(f"Incompatible estimator {path}")
    return obj


def normalized(data, mean, std, device):
    return {key: ((value - mean) / std if key == "x" else value).to(device) for key, value in data.items()}


class Learners:
    """No reference to the playback runner, PPO optimizer, actor or simulator."""

    def __init__(self, device, seed, *, expanded=False, local=False):
        self.models = LOCAL_MODELS if local else EXTENDED_MODELS if expanded else MODELS
        self.device = device
        self.generator = torch.Generator().manual_seed(seed)
        self.nets, self.optim, self.best = {}, {}, {}
        self.mean = self.std = None
        for model in self.models:
            # Network initialization must not perturb the rollout RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                net = network(model, HISTORY).to(device)
            self.nets[model] = net
            self.optim[model] = torch.optim.AdamW(net.parameters(), lr=5e-4)

    def calibrate(self, initial):
        # Same units as the offline MLP. Use only eligible training endpoints.
        sample = torch.cat([d["x"][d["ids"]] for d in initial])
        if not len(sample) or not torch.isfinite(sample).all():
            raise RuntimeError("No usable calibration samples")
        self.mean = sample.mean(0)
        self.std = sample.std(0, unbiased=False).clamp_min(0.001)

    def update(self, raw):
        ids = raw["ids"]
        if not len(ids):
            return {}
        data = normalized(raw, self.mean, self.std, self.device)
        shuffled = ids[torch.randperm(len(ids), generator=self.generator)]
        losses = {model: [] for model in self.models}
        seen = dict.fromkeys(self.models, 0)
        for net in self.nets.values():
            net.train()
        # Share the exact same feature tensor, targets and sample order. Balance
        # the final minibatch to avoid a last optimizer step on one example.
        for batch in shuffled.chunk((len(ids) + 511) // 512):
            with_normals = bool(raw["ok"][batch].any())
            group = batch.to(self.device)
            x = window(data, group, HISTORY)
            for model, net in self.nets.items():
                # Zero gradient alone would still let AdamW momentum/decay move weights.
                if not with_normals and model not in CONTACT_MODELS:
                    continue
                out = predict(model, net(model_input(model, x)), data, group)
                loss = objective(out, data, group)
                optimizer = self.optim[model]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses[model].append(loss.detach() * len(batch))
                seen[model] += len(batch)
        return {m: float(torch.stack(v).sum() / seen[m]) for m, v in losses.items() if v}

    def validate(self, val, iteration, plan, root, *, rescore=False):
        data = normalized(val, self.mean, self.std, self.device)
        scores = {}
        for model, net in self.nets.items():
            if rescore:
                # A resumed simulation can diverge despite the same scene seed.
                prior = copy.deepcopy(net)
                prior.load_state_dict(self.best[model]["weights"])
                prior_output = evaluate(model, prior, data, HISTORY)
                old = validation_error(prior_output, data)
                if model == "J":
                    self.best[model]["raw_mae"] = validation_error({"normal": prior_output["unweighted"]}, data)
                if not np.isfinite(old):
                    raise RuntimeError("Invalid restored estimator on new validation capture")
                self.best[model].update(val_mae=old, protocol=plan)
                save(root / f"{model}.pt", self.best[model])
            output = evaluate(model, net, data, HISTORY)
            mae = validation_error(output, data)
            # With every correction declined, J can tie B for many validations.
            # Use ungated validation MAE only as a tie-breaker, never test data.
            raw_mae = validation_error({"normal": output["unweighted"]}, data) if model == "J" else mae
            scores[model] = mae
            if not np.isfinite(mae) or not np.isfinite(raw_mae):
                raise RuntimeError(f"Nonfinite validation MAE in {model}")
            prev = self.best.get(model)
            if prev is None or (mae, raw_mae) < (prev["val_mae"], prev.get("raw_mae", prev["val_mae"])):
                self.best[model] = dict(
                    model=model,
                    weights={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    mean=self.mean,
                    std=self.std,
                    history=HISTORY,
                    best_iteration=iteration,
                    val_mae=mae,
                    protocol=plan,
                )
                if model == "J":
                    self.best[model]["raw_mae"] = raw_mae
                save(root / f"{model}.pt", self.best[model])
            print(f"검증 {iteration}  {model} MAE {mae:.3f}°  best {self.best[model]['val_mae']:.3f}°", flush=True)
        save(
            root / "last.pt",
            dict(
                plan=plan,
                iteration=iteration,
                best=self.best,
                weights={m: net.state_dict() for m, net in self.nets.items()},
                optim={m: opt.state_dict() for m, opt in self.optim.items()},
                rng=self.generator.get_state(),
            ),
        )

        return scores

    def restore(self, path, plan, root):
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        last = ckpt["plan"]
        if set(ckpt["best"]) != set(self.models):
            raise ValueError("Estimator groups differ. Resume with the original model set.")
        for key in ("version", "task", "sha256", "num_envs", "seed", "steps", "history"):
            if last[key] != plan[key]:
                raise ValueError(f"Estimator resume mismatch in {key}")
        self.best = ckpt["best"]
        first = self.best[self.models[0]]
        self.mean, self.std = first["mean"], first["std"]
        for model in self.models:
            state = self.best[model]
            if (
                state["model"] != model
                or state["history"] != HISTORY
                or not torch.equal(state["mean"], self.mean)
                or not torch.equal(state["std"], self.std)
            ):
                raise ValueError("Estimator normalization or history mismatch")
        self.generator.set_state(ckpt["rng"])
        for model in self.models:
            self.nets[model].load_state_dict(ckpt["weights"][model])
            self.optim[model].load_state_dict(ckpt["optim"][model])
            save(root / f"{model}.pt", self.best[model])
        return ckpt["iteration"]


def final_report(test, best, reference, title):
    predictions, saved = {}, {}
    for model in best:
        for name, ckpt in [(model, best[model]), (f"offline-{model}", reference.get(model))]:
            if ckpt is None:
                continue
            net = network(model, HISTORY)
            net.load_state_dict(ckpt["weights"])
            data = normalized(test, ckpt["mean"], ckpt["std"], "cpu")
            predictions[name] = evaluate(model, net, data, HISTORY)
            if name == model:
                saved[name] = dict(
                    validation_mae=ckpt["val_mae"],
                    epoch=ckpt["best_iteration"],
                    forward_us=forward_us(net, data, HISTORY),
                )
    report = comparison(test, predictions, saved).replace(" · epoch ", " · iteration ")
    return report.replace("# S10 지면 추정기 비교", f"# S10 지면 추정기 비교 · {title}")


def collect_and_fit(stream, learners, args, plan, start):
    root = args.output
    # On resume the held-out scene is regenerated with the original seed. Decorrelate
    # the new training stream once the fixed validation/test capture is complete.
    held = 2 * split_size(args.num_envs)
    windows = Windows(
        args.num_envs - held,
        np.random.SeedSequence([args.seed, 31, start]),
        expanded=getattr(args, "expanded", False),
        local=getattr(args, "local", False),
    )
    capture = Capture(args.num_envs, args.seed)
    initial = []
    sets, coverage = None, {}
    checks = []
    clock = time.perf_counter()
    for i in range(1, args.iterations + 1):
        batch = block([stream.read() for _ in range(STEPS)])
        training = {k: v[:, held:] for k, v in batch.items()}
        quality = check_labels(training)
        fresh = windows.build(training)
        if learners.mean is None:
            initial.append(fresh)
            losses = {}
            if i == min((ROUND_STEPS + STEPS - 1) // STEPS, args.iterations):
                learners.calibrate(initial)
                for samples in initial:
                    losses = learners.update(samples)
                initial.clear()
        else:
            losses = learners.update(fresh)
        just_captured = False
        if sets is None:
            remaining = plan["capture_steps"] - (i - 1) * STEPS
            capture.add(batch, min(STEPS, remaining))
            if remaining <= STEPS:
                sets, coverage = capture.finish()
                just_captured = True
                for subset, stats in coverage.items():
                    print(
                        f"{subset}  {stats['episodes']} episodes  recovery={stats['mode/Recovery']}  "
                        f"step slope={stats['slope_gt3deg/step']}/{stats['loaded/step']}",
                        flush=True,
                    )
                if start:
                    torch.manual_seed(args.seed + start + 71)
        iteration = i + start
        final = i == args.iterations
        validate = sets is not None and (just_captured or final or i % args.eval_every == 0)
        if validate:
            scores = learners.validate(sets["val"], iteration, plan, root, rescore=bool(start and just_captured))
            checks.append(dict(iteration=iteration, val_mae=scores))
        if validate or i <= 4 or i % 10 == 0:
            missing = {key: gaps(stats) for key, stats in {"train": windows.totals, **coverage}.items()}
            if just_captured or final:
                for subset, names in missing.items():
                    if names:
                        print(f"표본 없음  {subset}  {', '.join(names)}", flush=True)
            elapsed = time.perf_counter() - clock
            record = dict(
                iteration=iteration,
                plan=plan,
                elapsed_s=elapsed,
                start_iteration=start,
                validation=checks,
                coverage=coverage,
                counts=dict(windows.totals),
                missing=missing,
                last_batch=quality,
                loss=losses,
                best={m: dict(iteration=v["best_iteration"], mae=v["val_mae"]) for m, v in learners.best.items()},
            )
            atomic_text(root / "run.json", json.dumps(record, indent=2, allow_nan=False))
            loss_text = " ".join(f"{m}={v:.5f}" for m, v in losses.items()) or "normalization"
            print(
                f"Ground {iteration}/{args.iterations + start}  {elapsed / i:.2f}s/iter  "
                f"windows={windows.totals['windows']}  recovery_episodes={windows.totals['episodes_with/Recovery']}  "
                f"labels={quality['usable']:.1%}  {loss_text}",
                flush=True,
            )
    return sets["test"]


def frozen_group(root):
    plan = json.loads((root / "plan.json").read_text())
    models = tuple(plan["models"])
    if models not in (MODELS, EXTENDED_MODELS, LOCAL_MODELS):
        raise ValueError("Unknown ground estimator group")
    states = {m: snapshot(root / f"{m}.pt", m) for m in models}
    for m, state in states.items():
        if state["protocol"] != plan:
            raise ValueError(f"{m} does not belong to the selected online run")
    return states


def collect_test(stream, args):
    capture = Capture(args.num_envs, args.seed)
    for start in range(0, CAPTURE_STEPS, STEPS):
        count = min(STEPS, CAPTURE_STEPS - start)
        batch = block([stream.read() for _ in range(count)])
        capture.add(batch, count)
    sets, coverage = capture.finish()
    atomic_text(args.output / "run.json", json.dumps(dict(evaluation_only=True, coverage=coverage), indent=2))
    return sets["test"]


def run(args):
    import fcntl

    from ..stop_recovery_evaluation import prepare
    from ..validation.training_guard import active_training

    if not 64 <= args.num_envs <= 1024 or min(args.iterations, args.eval_every) < 1 or not 0 <= args.seed < 2**31:
        raise ValueError("Expected 64..1024 worlds, positive iterations and validation interval, and nonnegative seed")
    if active_training():
        raise RuntimeError("주행 학습이 실행 중입니다. 종료한 다음 지면 추정기 학습을 실행하세요.")
    Path("logs").mkdir(exist_ok=True)
    with Path("logs/ground_online.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.checkpoint = args.checkpoint.resolve(strict=True)
        cfg, agent = prepare(args)
        frozen = frozen_group(args.evaluate_from) if args.evaluate_from else None
        if frozen:
            args.expanded = tuple(frozen) == EXTENDED_MODELS
            args.local = tuple(frozen) == LOCAL_MODELS
        grids = configure(cfg, args)
        plan = dict(
            version=4 if args.local else 3 if args.expanded else 2,
            models=list(LOCAL_MODELS if args.local else EXTENDED_MODELS if args.expanded else MODELS),
            training_worlds=0 if frozen else args.num_envs - 2 * split_size(args.num_envs),
            worlds_per_holdout=split_size(args.num_envs),
            task=args.task,
            checkpoint=str(args.checkpoint),
            sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            seed=args.seed,
            history=HISTORY,
            num_envs=args.num_envs,
            steps=STEPS,
            dt=0.02,
            iterations=0 if frozen else args.iterations,
            evaluation_from=str(args.evaluate_from) if frozen else None,
            stairs=args.stairs,
            capture_steps=CAPTURE_STEPS
            if frozen or args.iterations * STEPS >= CAPTURE_STEPS
            else min(ROUND_STEPS, args.iterations * STEPS),
            tiles=bank(args.seed, stairs=args.stairs),
            resume=str(args.resume) if args.resume else None,
            benchmark=str(args.benchmark) if args.benchmark else None,
            reference=str(args.reference) if args.reference else None,
        )
        reference = {}
        if args.reference:
            reference = {m: snapshot(args.reference / f"{m}.pt", m) for m in MODELS}
        benchmark = None
        if args.benchmark:
            old, records = read_manifest(args.benchmark)
            if reference and any(obj["protocol"] != old for obj in reference.values()):
                raise ValueError("Offline reference and evaluation benchmark are not paired")
            benchmark = make_data(args.benchmark, records, "test", HISTORY)
        args.output.mkdir(parents=True, exist_ok=False)
        atomic_text(args.output / "plan.json", json.dumps(plan, indent=2))
        print(
            f"지면 추정기 {'/'.join(plan['models'])}  {args.output.resolve()}\n고정 정책  {args.checkpoint}", flush=True
        )
        test, best = simulate(args, plan, cfg, agent, grids, frozen)
        title_test = "수직 계단 시험 (step)" if args.stairs else "새 지형"
        for title, data, name in ((title_test, test, "report"), ("기존 고정 시험", benchmark, "benchmark")):
            if data is None:
                continue
            report = final_report(data, best, reference, title)
            atomic_text(args.output / f"{name}.md", report)
            print(report.split("## 접촉")[0], flush=True)
        print("지면 추정기 평가 완료" if frozen else "지면 추정기 학습 완료", args.output.resolve(), flush=True)


def simulate(args, plan, cfg, agent, grids, frozen):
    import gymnasium as gym

    from isaaclab.app import launch_simulation

    from isaaclab_rl.entrypoints.common import close_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from ..training import create_playback_runner

    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg)
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            runner = create_playback_runner(wrapped, agent)
            runner.load(str(args.checkpoint), map_location=wrapped.device)
            policy = runner.get_inference_policy(device=wrapped.device)
            stairs = np.array([t["surface"].get("vertical", False) for t in plan["tiles"]]) if args.stairs else None
            stream = Stream(wrapped, policy, grids, args.seed, stairs)
            original = copy.deepcopy(policy.state_dict())
            if frozen:
                test, best = collect_test(stream, args), frozen
            else:
                learners = Learners(wrapped.device, args.seed, expanded=args.expanded, local=args.local)
                start = learners.restore(args.resume, plan, args.output) if args.resume else 0
                test = collect_and_fit(stream, learners, args, plan, start)
                best = learners.best
            if any(not torch.equal(t, original[k]) for k, t in policy.state_dict().items()):
                raise RuntimeError("Frozen playback policy changed!")
            return test, best
        finally:
            close_env(env)
