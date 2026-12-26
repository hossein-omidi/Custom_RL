# PPO pilot and acceptance checks

Use a fresh run directory. The reward and random streams changed. Keep old
checkpoints and trajectories separate. From the repository root, install the
project and its test dependencies in your environment.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_env_checker.py tests/test_ppo_controller_cadence.py tests/test_pipeline_contracts.py tests/test_ppo_package_contract.py
python scripts/check_ppo_resolution.py --steps 128 --seed 42 --line 0.2
python scripts/experiment.py train --config configs/roughing.yaml --preflight-only
python scripts/experiment.py train --config configs/finishing.yaml --preflight-only
```

The direct trainer resolves mode YAML defaults. Explicit CLI values take
precedence. Use the per-seed training_config.json environment kwargs to
reconstruct a run. Use the experiment launcher for YAML overrides. Keep
one mode per experiment. The direct trainer still defaults to one seed.

## Reward and resolution

For a nominal 900 mm pass with four inserts, 0.20 mm/tooth and 4000 rpm,
duration is 16.875 s. At 1 ms cadence, the undiscounted speed charge is
16875 times the weight divided by 24. Weights 2, 0.005 and 0 cost 1406.25,
3.515625 and 0. Ideal productivity before terminal bonus is 41.667 for
1 mm roughing and 40 for 1 mm finishing. Zero is the baseline because no
energy model is calibrated. At fixed depth the roughing volume term alone
does not distinguish equal-volume passes with different durations.
For a trained ablation, create separate mode YAML overrides with
`extends: roughing.yaml` or `extends: finishing.yaml` and only change
`reward.omega_cost_weight`. Repeat the same seeds, validation set and budget.
Compare held-out completion, safety, RMS, nominal MRR and command variation.

Sensor mean square averages squared physical sensors at each accepted node,
then integrates by the composite trapezoid rule over one environment step
and divides by elapsed time. The gate uses raw RMS. Clipping affects only
the quadratic costs. Safety checks the greatest absolute sampled displacement
including the initial and final states, with the configured interval grace.
An optional process impulse occurs after quadrature and enters the next
interval. Peaks between accepted nodes can be missed.

The resolution script compares 250, 100 and 50 microseconds under matched
input and noise at a fixed 1 ms cadence. The default 128 ms pilot at 1 mm
gives sensor RMSE against 50 microseconds of about 1.81 and 1.23 micrometres
respectively. Both modes use the same physical depth in this check. Repeat at
different lines, speeds, depths and near the safety boundary before declaring
convergence. A finer simulation is a reference with its own discretization error.

## Training evidence

Start with a pilot. Keep the nominal episode cap for coverage assessment.
Inspect initial_coverage.json and training_coverage.json per seed. The counts
refer to controller transitions by end-of-transition progress decile. Examine
saturation, early failures, and completed passes. A zero late bin rules out
full coverage. Nonzero bins alone cannot establish adequate experience.
At the nominal initial depth mean of -0.7 and log SD of -1, about 20.7 percent
of Gaussian depth samples fall below -1 before clipping. Check this empirically
before tuning exploration. Clip range and target KL are separate PPO settings.

For independent training runs after pilot acceptance, for example

```bash
python scripts/experiment.py run --config configs/roughing.yaml --seeds 0 1 2
python scripts/experiment.py run --config configs/finishing.yaml --seeds 0 1 2
```

The evaluation seed selects operating lines. Each scenario and replica selects
one reset stream shared across policies. Initial perturbations, acceleration,
process noise and observation noise use separate streams. Material properties
and geometry remain fixed. Repeated sampling does not validate their accuracy.

Report the completion, safety, unproductive and timeout counts over all trials.
Trajectory bands are conditional on available runs. SD uses divisor n-1 and
is undefined at n=1. Use interval RMS for physical comparisons since signed
signals can cancel. Compute a mean over replicas for each scenario, then an
equal-weight mean across scenarios for each trained policy. Report individual
seed means and their sample SD. Do not treat paired replicas as independent
trained policies. Five lines by five replicas is a pilot design. Increase lines
or replicas based on the observed uncertainty of the intended paper metric.
