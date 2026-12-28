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

For constant radial immersion, nominal volume increment equals immersion times
depth times in-pass travel in mm. Roughing divides by the reference volume at
12 mm, finishing by the volume at its actual fixed depth. A vibration gate
multiplies each fraction. The continuous costs use sensor mean squares
integrated at accepted RK nodes and a quadratic normalized speed proxy.
A negative alive term charges elapsed time. A qualified completion adds one
plus pass_rate_weight times total nominal volume divided by total elapsed time
and reference MRR at maximum speed and reference depth. The two productivity
coefficients are 2.5 each in roughing and 0.2 each in finishing. With the
default 900 mm pass, a safe 1 mm constant cut at 4000 rpm without vibration
would earn about 1.357 and 1.340 respectively before discounting.

The roughing quota is a 0.5 mm equivalent mean depth. Zero cutting over the
pass fails. A local minimum depth requires an explicit positive plant.ap_min.
Finishing controls only speed at a fixed 1 mm. The 3 mm displacement threshold
applies to both configured sensors at accepted nodes. No inter-sample or
whole-plate bound is implied. Treat the outputs as nominal swept volume, not
a reconstruction of actual chip volume. Check the assumed spindle and depth
command bandwidth before making any claim about machining hardware.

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
