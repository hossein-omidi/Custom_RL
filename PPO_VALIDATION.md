# Time-domain PPO validation

Start in the repository root with a fresh run name. Use the two mode YAMLs with
`scripts/experiment.py` or the unified trainer. The registered environment alone
retains legacy reward defaults for old checkpoints. The exact settings of each
new run live in `logs/seed_N/training_config.json`. Retrain for the revised reward.
Keep older runs separate because reward units and boundary handling changed.

## Preflight and short tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_env_checker.py tests/test_pipeline_contracts.py tests/test_ppo_controller_cadence.py tests/test_ppo_package_contract.py tests/test_ppo_sweep.py tests/test_sweep_analysis.py tests/test_ppo_economics_history.py verification/test_integrated_plate.py verification/test_open_loop_response.py
python scripts/check_ppo_resolution.py --steps 128 --line 0.2
python scripts/check_ppo_resolution.py --mode roughing --rpm 2000 --depth 6 --steps 200
python scripts/experiment.py train --config configs/roughing.yaml --preflight-only
python scripts/experiment.py train --config configs/finishing.yaml --encoder gru --preflight-only
python scripts/experiment.py run --config configs/roughing.yaml --run-name smoke_r --encoder mlp --vec-env dummy --n-envs 2 --n-steps 64 --batch-size 32 --n-epochs 2 --total-timesteps 256 --max-episode-steps 64 --n-eval-episodes 1 --n-episodes 1 --n-mc 2
python scripts/experiment.py run --config configs/finishing.yaml --run-name smoke_f --encoder gru --vec-env dummy --n-envs 2 --n-steps 64 --batch-size 32 --n-epochs 2 --total-timesteps 256 --max-episode-steps 64 --n-eval-episodes 1 --n-episodes 1 --n-mc 2
```

The 64 ms cap tests administrative timeout handling. Omit it for every physical
experiment. Vary RPM, depth, seed and line in the resolution check. The finest
25 µs result is a numerical reference with its own error. Compare failure
decisions as well as sensor RMSE on the shared interval.

## Reward and modes

For fixed radial width and feed per tooth, use applied speed s = omega/omega_max,
and d = ap/ap_max in roughing or 1 in finishing (episode-specific normalization).
The reward is dp*(A*s*d - B*W2 - C*V2 - D*s*s - move_weight*M) + terminal.
W2 and V2 are sensor means of squared endpoint displacement and velocity
normalized before squaring by 3 mm and 1 m/s respectively. Interval peaks
still govern safety. M sums squared applied changes divided by squared actuator
ranges over controllable axes only. First move is free. Set move_weight to
zero for ablation (default 0.05). Keep decision cadence fixed across comparisons.
A,B,C,D are 1,.5,.1,.015 for roughing and .25,1,.2,.05 for finishing.
These are analytical starting points. Check independent seeds and actuator traces.

dp is the active travel increment divided by planned cut length, excluding
approach and overshoot. This estimates a distance average before discounting.
Report nominal volume / elapsed time independently for actual pass throughput.
Success earns +1 (roughing requires 0.5 mm equivalent swept depth), physical
failure or unproductive completion earns -5, administrative cutoff adds zero.
Finishing samples 1–3 mm once per training episode unless pinned.
Use a fresh run for this objective.

## Full horizon and encoder comparison

```bash
python scripts/experiment.py train --config configs/roughing.yaml --run-name pilot_r --total-timesteps 49152 --n-eval-episodes 2 --eval-freq 24576
python scripts/experiment.py train --config configs/finishing.yaml --run-name pilot_f --total-timesteps 49152 --n-eval-episodes 2 --eval-freq 24576
```

Inspect initial_coverage.json, training_coverage.json, evaluation_episodes.csv
and TensorBoard under each seed. Look for late-pass visits, safety failures,
zero-depth saturation, clipped actions, KL, clip fraction and value fit. A pilot
with no completed passes provides no evidence of full-pass performance.
Increase the pilot budget or investigate failed trajectories before scaling up.

Nominal mlp uses one observation. Both stack and gru default to 40 rows, each
containing the existing observation, previous normalized command and validity
flag. At 1 ms the observed span is 39 ms. Set --history-steps for an ablation.
The shared bias-free 32-unit GRU starts from zero for each window. The final
hidden vector and the latest row feed both heads. SB3 PPO retains its usual
rollout buffer. Never carry the hidden vector through shuffled minibatches.

Example matched study after pilot acceptance, using a fresh run for each model

```bash
python scripts/experiment.py run --config configs/roughing.yaml --run-name r_mlp --encoder mlp --seeds 0 1 2
python scripts/experiment.py run --config configs/roughing.yaml --run-name r_stack --encoder stack --seeds 0 1 2
python scripts/experiment.py run --config configs/roughing.yaml --run-name r_gru --encoder gru --seeds 0 1 2
python scripts/compare_ppo_encoders.py runs/ppo/r_mlp runs/ppo/r_stack runs/ppo/r_gru --out runs/ppo/paired_r
```

Repeat independently with finishing.yaml and unique finishing run names.
For large studies set evaluation.trace_scenarios to 1 in an inherited YAML
to retain full trajectories for just the first scenario and terminal samples
for others. Every trial contributes all steps to physical summary statistics.
The default retains every trajectory and can require substantial memory.

Post-training data and figures are in evaluation/ and plots/ under each run.
Recreate figures with python scripts/experiment.py plot --run-dir runs/ppo/r_mlp.
Use separate directories when changing the evaluated conditions. The default
overwrite setting replaces an existing evaluation. Monte Carlo bands describe
available replicas of a single scenario. Sample SD is undefined at n=1.
Report failures alongside RMS and nominal MRR. Qualified MRR scores an
incomplete pass as zero. It is a performance score, distinct from observed MRR.
Compare equally weighted scenario means within each policy, then summarize
paired differences across independent training seeds. Repeatability of the
simulator does not establish validity of material and cutting parameters.
