# S10 common research evaluation

No training or simulator execution is performed by the plotting commands. The research suite
uses the existing evaluator, fixed planar slopes, LowRoughTerrainCfg and TerrainSafeRootReset.
It is distinct from the strict Stage1 gate. Each condition defaults to three parallel repeats.
Nominal dynamics, no observation noise; only the named push test receives a +0.12 m/s world-X
velocity impulse at 8 s. All standard cases last 20 s. Optional long stop lasts 60 s.

## Commands (from repository root)

```bash
# CPU/syntax tests
uv run --locked python -m compileall -q src scripts tests
uv run --locked pytest -q tests/test_research_analysis.py tests/test_stage1_v15.py tests/test_stage1_v16.py

# V5 / V15 Drive, identical case matrix
uv run --locked python scripts/evaluate.py --suite research --task Research-S10-Stage1-Drive --checkpoint logs/rsl_rl/s10_stage1_drive_v5/2026-12-07_00-48-54/model_4999.pt --output results/research_v5_drive
uv run --locked python scripts/evaluate.py --suite research --task Research-S10-Stage1V15-Drive --checkpoint logs/rsl_rl/s10_stage1_drive_v15/2026-12-14_23-17-34/model_4999.pt --output results/research_v15_drive

# V5 / V15 Walk
uv run --locked python scripts/evaluate.py --suite research --task Research-S10-Stage1-Walk --checkpoint logs/rsl_rl/s10_stage1_walk_v5/2026-12-07_06-29-52/model_4999.pt --output results/research_v5_walk
uv run --locked python scripts/evaluate.py --suite research --task Research-S10-Stage1V15-Walk --checkpoint logs/rsl_rl/s10_stage1_walk_v15/2026-12-15_03-12-59/model_4999.pt --output results/research_v15_walk

# Offline comparison (or pass one directory for a single model)
uv run --locked python scripts/plot_evaluation.py results/research_v5_drive results/research_v15_drive --output results/compare_v5_v15_drive
uv run --locked python scripts/plot_evaluation.py results/research_v5_walk results/research_v15_walk --output results/compare_v5_v15_walk

# Offline estimator/curriculum log analysis
uv run --locked python scripts/plot_training.py --run logs/rsl_rl/s10_stage1_walk_v15/2026-12-15_03-12-59 --checkpoint logs/rsl_rl/s10_stage1_walk_v15/2026-12-15_03-12-59/model_4999.pt --output results/training_v15_walk

# V16 fresh training only after CPU and local simulation smoke checks
bash scripts/legacy/train_stage1_v16.sh both
# Evaluate a future V16 checkpoint using --task Research-S10-Stage1V16-Drive or -Walk.
```

Use --category tracking/estimator/gait/standing/all with the evaluator or plotting tool.
Gait is Walk-only. Use --research-detail to expand terrain motion cases; --long-stop for
60 s stop; --detail on plotting for all individual time-series plots. Select the same options,
seed and repeats for each model. Output directories must not exist. Use the trusted local
checkpoint only for offline checkpoint inspection.

## Data contract

- trace.npz, metadata.json, environment.json, summary.json are evaluator outputs.
- research_time and research_* are pre-action samples. The policy sees research_command;
  research_requested is the common external command. Tracking uses the latter for comparison.
  Body XYZ estimation uses the pre-action velocity_target observation and estimator output.
  Legacy keys retain their previous timing. V5 estimator is unavailable (not zero).
- First done row and all later rows are excluded, even if reset recovers; report planned
  and valid samples and survival. Completed stop displacement is unavailable after failure.
- X/Y in m/s, yaw in rad/s. The requested command is the reference, including commands outside
  older training ranges; training_ranges is saved. V5 Walk 1.0 m/s exceeds its 0.8 m/s training range.
- Ground slope is estimated from sampled heights near the four wheel centers, in world X.
  Report ground-ray validity and matching slope fraction; rough span is a proxy, not proof of
  a particular foot-level surface amplitude. The slope plate itself has no plateau.
- Gait frequency/duty are measured over at least two complete contact cycles; scheduled
  quantities are separate. The foot trajectory is the wheel-link center in body coordinates,
  not the rolling contact point. Theory uses the existing scheduler and nominal URDF.
- Repeats: CSV aggregates give equal trial weighting and sample standard deviation; aggregate
  terrain/command plots summarize trial-level RMSE, not pooled RMSE. Missing values stay empty.
- V15 context_count records completed primary-context episodes, not time steps. The V15
  unlocked_speed field is preview history; speed_stage is actual open ceiling. V16 separates them.
- Old traces without research schema are not silently reinterpreted. Legacy evaluation and
  comparison tools remain available.

## Verification

Run CPU tests and a local small-repeat evaluation before a full sweep. No trained policy
performance is established by syntax or synthetic tests.
