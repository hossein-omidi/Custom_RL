# Phase-domain milling studies and figures

## Recover previous results first

The original phase_study uses Matplotlib Agg and saves PNGs after both simulations. Nothing pops up. The path is relative to the working directory where you ran Python. Preflight and unit tests produce no study figures. The separate screening snippet in the earlier guide only wrote data. In PowerShell, from your project root, locate any saved data with

```powershell
Get-Location
Get-ChildItem -Path . -Recurse -File -Include summary.json,open.npz,closed.npz,sensors.png | Select-Object -ExpandProperty FullName
```

The patch targets the phase-domain-simulator branch with V2 phase_study, phase_control and phase_simulator. Base Git blobs start with 529f081, c83f450 and 6e4029e respectively. Save local edits first. From the project root with the patch beside it or copied into the root, use the correct patch path.

```bash
git status --short
git apply --check Phase_Reporting_MC.patch
git apply Phase_Reporting_MC.patch
python -m pip check
python -m scripts.MPC.phase_study --help
python -m unittest discover -s tests -p "test_phase*.py" -v
```

Use the existing project environment with NumPy, SciPy, Gymnasium, CasADi/IPOPT and Matplotlib. Gymnasium is imported by the base package. No training or policy loads. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1 before Python if appropriate. Tested with CasADi 3.8.2.

Replot an existing directory after patching. Substitute your actual folder, including one with only the V2 open run and its JSON entry. Each report prints an absolute file URI. Open index.html in your browser. Replotting refreshes named PNGs and index.html in that folder while retaining raw data. Preserve any hand-edited figures first.

```bash
python -m scripts.MPC.phase_report results/smoke_R
python -m scripts.MPC.phase_report results/smoke_F
```

```powershell
Start-Process (Resolve-Path results/smoke_R/index.html).Path
```

A V2 archive needs summary.json plus matching NPZ files with 19 node columns, 11 interval columns and, for closed loop, 9 estimate columns. Archived V2 runs assume four teeth. Rerun for absent force, chip or optimization records. An empty directory or a V1 archive cannot reconstruct them.

## Run the suite

Use a fresh output path per simulation. The eight numbers are four example (x,y) pairs in metres. Replace them with measured positions. Input speed is rpm, depth mm and line m. The new runner writes its open report before starting closed loop. Choose --loop open, closed or paired (default). For an ensemble, trial_0000 gets a gallery and other trials retain raw data. Replot any one trial using phase_report on its directory. Exit status is nonzero if any trial terminates abnormally. Inspect the saved status before continuing. Never discard a trial because it reached the limit.

### A. Open-loop screening and regeneration

Run each command separately. The first case below intentionally exercises a safety stop. Avoid chaining with &&. The second disables the dynamic regenerative contribution while retaining static chip load, insert engagement and structural dynamics. This is a numerical control experiment. The comparison requires identical configuration apart from the switch and path.

```bash
python -m scripts.MPC.phase_study roughing results/regen --loop open --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 800 --depth 1 --count 600
python -m scripts.MPC.phase_study roughing results/static --loop open --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 800 --depth 1 --count 600 --no-regeneration
python -m scripts.MPC.phase_report results/regen --baseline results/static
```

Open results/regen/index.html. The comparison uses the common full intervals and complete pitch windows only. The separate plots retain each observed trajectory, including its safety endpoint. At 400 and 800 steps per pitch, the example with regeneration reached the 4 mm limit in interval 469. The disabled case completed 600 intervals with about 1.19 mm peak. Repeat with --steps 800 and new directories. Growth and a matched feedback-off experiment are evidence of regenerative amplification in this model. A large forced response, an order peak or a stop alone cannot establish chatter.

Vary one factor at a time around the reference. The finishing example also tests a second cutter path and a nonzero initial perturbation. These are candidate scenarios, not a stability classification.

```bash
python -m scripts.MPC.phase_study roughing results/speed --loop open --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 2000 --depth 1 --count 600
python -m scripts.MPC.phase_study roughing results/depth --loop open --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 800 --depth .1 --count 600
python -m scripts.MPC.phase_study roughing results/line --loop open --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 800 --depth 1 --line .5 --count 600
python -m scripts.MPC.phase_study finishing results/perturbed --loop open --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 1600 --depth .1 --line .5 --initial-std 1e-8 1e-6 --count 600 --seed 12
```

With identical fixed commands, initial state and noise, both open strategies implement the same plant. A finishing closed run fixes depth, while roughing permits changes to both depth and speed.

### B. Closed and paired studies

```bash
python -m scripts.MPC.phase_study finishing results/finish --points .83 .2 .83 .83 .42 .2 .42 .83 --count 45 --horizon 4 --noise 1e-7 1e-5 --disturbance .01
python -m scripts.MPC.phase_study roughing results/closed --loop closed --points .83 .2 .83 .83 .42 .2 .42 .83 --count 85 --horizon 8
python -m scripts.MPC.phase_study roughing results/rough_pair --loop paired --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 2000 --depth .1 --count 400 --horizon 40 --block 4
python -m scripts.MPC.phase_study finishing results/finish_pair --loop paired --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 2000 --depth .1 --count 400 --horizon 40 --block 4
```

Start with the short examples. For a stronger challenge repeat the last two commands at 800 rpm, 1 mm and 600 events in fresh folders. Check solver feasibility and report early stops. No suppression guarantee. A 40-event horizon at 40 events per pitch covers one tooth. Compare prediction_substeps 2 and 4 via --prediction_substeps, hold measurement events fixed, and check --estimation_horizon 8 against 16. Test --steps 400 and 800 separately from prediction refinement. Hold initial conditions, seed and commands fixed when checking the plant. Actual wall time can be much longer than simulated time.

### C. Monte Carlo across independent runs

```bash
python -m scripts.MPC.phase_study roughing results/mc_R --points .83 .2 .83 .83 .42 .2 .42 .83 --count 44 --horizon 4 --noise 1e-7 1e-5 --disturbance .01 --initial-std 1e-8 1e-6 --replicas 3 --seed 42
python -m scripts.MPC.phase_study finishing results/mc_F --points .83 .2 .83 .83 .42 .2 .42 .83 --count 85 --horizon 8 --noise 1e-7 1e-5 --disturbance .01 --replicas 5 --seed 101
python -m scripts.MPC.phase_study roughing results/mc_open --loop open --points .83 .2 .83 .83 .42 .2 .42 .83 --count 600 --rpm 800 --depth 1 --disturbance .01 --replicas 5 --seed 101
python -m scripts.MPC.phase_report results/mc_R
python -m scripts.MPC.phase_report results/mc_R/trial_0001
```

These small pilots test wiring. Plan independent experiments for initial state only, disturbance only, measurement noise only and combined sources. For open loop, measurement noise alone changes only measured channels. A closed loop also adjusts the commands. Do not mix rpm, depth or cutter-line groups into a single ensemble. Calibrate scales from data before publication. Material, geometric and coefficient uncertainty remain fixed. No automatic epistemic distribution is assumed.

Each run has independent generator streams for initialization, drive and measurements. Replica zero uses the root seed. Other seeds depend on root and replica index, independent of requested sample count. Paired runs restart with the same seed and share disturbances at the same phase index. Parameter choices and seed are saved for each run. No Monte Carlo samples are evaluated inside MHE, NMPC or RK stages. This is offline evaluation with one causal optimizer per closed trajectory.

Initial modal displacement and physical modal velocity are independent zero-mean Gaussian draws with the two --initial-std scales. At each encoder interval, --disturbance sets the SD of independent modal acceleration perturbations in m/s², held across every integration stage of that interval. --noise sets independent displacement and velocity measurement SDs in m and m/s at each node. These are phase-indexed uncertainties. Changing events per pitch changes their physical correlation and sampling. The model does not represent fixed physical-time white noise. Keep events constant for comparisons.

## Interpret the output

- sensors.png and operation.png show clean sensor response, held commands, accepted peaks relative to the limit, duration, residuals and timings where available. estimation.png distinguishes true, measured and estimated responses. feedback.png separates four-sensor RMSE against truth from residual RMS against measurement, plus moves and deadline ratios.
- optimizer.png shows optimal horizon cost, maximum predicted slack, window cost and next-node output prediction RMSE. Costs depend on horizon. A truncated safety step has no matching scheduled prediction. A solve starting at node k uses y[k] and past applied controls. Its first move governs interval k, and the predicted output is compared with node k+1. Timing includes online work and diagnostic extraction. Simulated actuation assumes zero computational latency.
- *_cutting.png uses the first RK stage of the first segment at each encoder event with the newly applied command and right-sided engagement. Chip plots mask disengaged teeth. The delay is absent until history is available. Force peaks between events may be missed. *_growth.png shows per-pitch angular RMS, sensor differences one pitch apart, cutter travel and cumulative nominal swept volume. Pitch differences use full windows of event endpoints. They can include feed-path effects.
- *_orders.png requires at least eight complete pitches. The first pitch and incomplete tail are discarded. A mean-removed Hann periodogram with E times Z samples/revolution gives displacement PSD in µm² per order. E is events/pitch and Z tooth count. A short record gives coarse resolution. Use longer records and check aliasing before interpreting peaks. An order is cycles/revolution. A variable-speed order spectrum cannot be relabeled in Hz.
- New NPZ arrays augment the V2 schema in PHASE_STUDY.md. cutting contains Fx,Fy,Fz in N, delay s (zero when inactive), current minus delayed axial displacement mm with zero startup convention, then Z raw thicknesses, Z effective thicknesses in mm and Z engagement flags. decisions has NMPC objective, maximum slack, eight predicted physical sensor outputs and MHE objective (NaN until solved). It has no rows for open loop.
- ensemble.json contains individual outcomes, status counts, scalar summaries for completed runs and closed-minus-open differences for complete matched pairs. A budget completion covers the requested interval count, which may be shorter than the pass. Report failure counts at each operating point. A small SD among survivors can hide many failures.
- *_statistics.npz stores phase_rad and mean, sd and n for sensors (four w, four v), optional measured channels, intervals (rpm, depth mm, peak m, angular RMS m and m/s) and completed MHE truth errors (four-sensor RMSE in m and m/s). Interval i spans phase[i] to phase[i+1]. A partial final interval contributes to the observed single-run integrals but is excluded from the common-grid statistics. Figures use µm and mm/s where labeled.

## Statistical definitions

For sensor signal w let P = sum of four w² values divided by four. Compute phase RMS as sqrt(∫P dθ / ∫dθ) and time RMS as sqrt(∫P dθ/ω / ∫dθ/ω). Use the respective trapezoids on accepted plant steps. Velocity follows the same rule. Peak is the largest absolute sensor displacement at accepted nodes. Volume sums radial width × axial depth × travel in consistent mm units. Nominal MRR divides by observed seconds. This omits stock evolution and loss of contact.

For n available independent replicas at fixed phase, mean = Σxᵢ/n and sample SD = sqrt(Σ(xᵢ−mean)²/(n−1)). The code uses an incremental centered sum of squares. Missing data remain absent. SD requires n≥2. Pointwise shading is descriptive variability, not a confidence interval. Support can change after failure. Never infer a causal difference by subtracting two survivor means. Paired scalar differences are computed before taking SD. For a scalar mean, pilot Monte Carlo standard error is s/√n. Plan sample size using a prespecified precision and report uncertainty for failure proportions separately. Repeated samples in one trajectory or four simultaneous sensors are not independent trials.

A failure during initialization raises an exception. A recorded solver failure or limit stop retains the observed prefix and produces a nonzero exit after reporting. If any trial folder is missing, investigate before aggregation. Do not present incomplete campaigns as complete studies.
