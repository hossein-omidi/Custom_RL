# Economic NMPC for phase-domain roughing and finishing

## Apply and run

This incremental patch follows Phase_Reporting_MC.patch. It uses the same plant, Chebyshev history, reduced CasADi transition, MHE, encoder clock and reporting/Monte Carlo modules. It does not change the simulated structural or cutting force equations.

From the repository root, with the patch saved there (or substitute its actual path):

```bash
git status --short
git apply --check Phase_Economic_NMPC.patch
git apply Phase_Economic_NMPC.patch
python -m scripts.MPC.phase_study --help
python -m unittest discover -s tests -p "test_phase*.py" -v
```

The new default objective is economic NMPC. The original objective weakly rewarded depth, penalized inverse spindle speed and weighted physical velocity strongly. In particular it used an axial floor of 0.01 mm, which prevented exact zero depth but allowed a physically unproductive pass. The current formulation has a defined productive floor and directly rewards nominal material removal rate.

## Mathematical definition

All lengths in the removal expressions below use mm and the physical time uses seconds. With p=2π/Z, f_z in mm/tooth and fixed radial width a_e, the advance per radian is c_f=f_z/p. At angular prediction stage i of length Δθ_i with held physical command (ω_i,a_i), nominal swept volume and time are

    ΔV_i = a_e c_f α_i a_i Δθ_i
    Δt_i = Δθ_i / ω_i

where α_i is the fraction of nominal feed travel inside the pass. It is obtained from the existing geometric progress row, independent of the instantaneous tooth gate. The final interval can be shorter. Tooth engagement already affects the dynamic force; multiplying swept-volume progress by the tooth gate would double-count engagement.

The horizon mean nominal MRR R = ΣΔV_i / ΣΔt_i. For roughing, define a_ref as the configured upper axial bound (plant ap_max if no cap is supplied). For finishing, a_ref is the fixed known depth. Let R_ref = a_e c_f a_ref ω_max. The dimensionless rate is

    r = R/R_ref
      = Σ(Δθ_i α_i a_i/a_ref) / Σ(Δθ_i ω_max/ω_i).

This is the physical-time average nominal removal rate over the predicted interval. At constant input and full feed engagement it equals (a_i/a_ref)(ω_i/ω_max). Using an arithmetic mean of a_i ω_i on the angular grid would give a different quantity for variable speed. With fixed finishing depth the numerator is independent of the speed, so maximizing R is equivalent to minimizing the horizon physical duration. Geometry still advances by fixed phase increments.

Let β_i = Δθ_i/Δθ, with Δθ the nominal encoder increment. Let L_i be the equally weighted mean over four sensors and the prediction substep endpoints of K_w(w/w_ref)^2 + K_v(v/v_ref)^2. The terminal L_N uses the last predicted output at the four sensors. Define ρ_i = (u_i-u_{i-1}) / (rate_limits Δθ/ω_{i-1}) componentwise for the actuated components. First move uses nominal prehistory. For blocked controls, ρ is charged only at the start of each block.

    J = -K_R r
        + [Σ β_i (L_i + K_ω(ω_i/ω_max)^2 + 1000 s_i²)
           + Σ_block K_Δ ||ρ_i||²] / Σ β_i
        + 0.05 L_N.

The speed magnitude penalty is a dimensionless operating preference, not spindle electrical energy. Velocity cost is a mild regularizer. The stage cost is phase averaged, and the economic rate is physical-time averaged. Both conventions are explicit. No new optimization states, integrator, stock evolution or nonlinear hard constraints have been introduced. The denominator is positive for the permitted positive speeds. The existing NLP remains nonconvex due to regenerative dynamics; local solver convergence does not establish a global optimum.

The predicted sensor displacement must satisfy |w| ≤ (0.8+s_i) w_limit, 0 ≤ s_i ≤ 0.2, on prediction substep endpoints. At w_limit=4 mm the soft guard is 3.2 mm and the hard predicted bound is 4 mm. Plant safety monitoring remains active at accepted integration nodes. Model reduction, discretization, disturbances and estimator error can still lead to a plant safety stop.

For roughing enforce a_min_productive ≤ a_i ≤ a_cap at each stage. Start at an admissible depth. No depth variable is introduced in finishing. Safety never silently relaxes the depth floor; if no feasible command is found, the run records failure. The positive lower bound enforces a minimum nominal depth, not actual net material removal; this simulator does not update the machined surface. Select the floor/cap from the machining specification. A highly productive pass may require a much larger floor than the default. If a given floor is infeasible, report the failure and rethink the operating specification separately.

## Initial tuning values

| Quantity | Roughing | Finishing |
|---|---:|---:|
| K_R | 1 | 1 |
| K_w | 0.25 | 1 |
| w_ref (mm) | 4 | 0.5 |
| K_v | 0.02 | 0.02 |
| v_ref (m/s) | 0.4 | 0.1 |
| K_ω | 0.005 | 0.1 |
| K_Δ | 0.001 | 0.001 |
| minimum axial depth (mm) | 0.1 | fixed depth |
| upper axial depth | plant cap (12 mm in current default) | fixed depth |
| speed slew (rad/s²) | 20000 | 20000 |
| depth slew (mm/s) | 20 | n/a |

These settings are engineering starting values, not experimentally identified weights. The velocity reference is separate from the safety bound. The safety limit is unchanged in finishing; the smaller displacement reference gives a stronger quality objective. Set a smaller reference or higher weight if finish quality requires it. A specified surface tolerance requires a surface-error model or appropriate measured output; a sensor displacement reference alone does not certify surface finish.

CLI overrides are --mrr-weight, --displacement-weight, --displacement-ref-mm, --velocity-weight, --velocity-ref, --speed-weight, --move-weight, --min-depth, --max-depth, --speed-rate and --depth-rate. For finishing, only --depth sets axial depth. Use the same cap and references when comparing weights, since changing the depth cap also changes R_ref. The effective roughing cap may be less than the plant's upper bound to reflect cutting-tool/stock limitations. Bounds do not change the plant's stock or stiffness.

## Representative experiments

Use fresh directories. Example four sensor coordinates (m) and uncertainty levels are illustrative. These commands use 40 events/pitch, 400 accepted nominal integration steps/pitch, two prediction substeps and an 8-event MHE window unless overridden. Start with:

```bash
python -m scripts.MPC.phase_study roughing results/econ_R --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 2000 --depth .1 --count 160 --horizon 12 --block 2
python -m scripts.MPC.phase_study finishing results/econ_F --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 2000 --depth .1 --count 120 --horizon 12 --block 2
python -m scripts.MPC.phase_study roughing results/econ_challenge --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 800 --depth 1 --min-depth .5 --max-depth 3 --count 600 --horizon 8 --block 2
```

At 800 rpm and 1 mm the open-loop baseline previously reached the 4 mm safety limit during interval 469. The study retains it and continues the closed run; a nonzero exit reports incomplete trial(s). Compare outcomes and common support, not full-duration scalar improvements when supports differ.

Preliminary horizon study: repeat at H=12,20,40 and block=2/4 (use comparable and affordable configurations). At 40 events/pitch, H=40 covers one full regenerative pitch; H=12 only 0.3 pitch. Test refinement to four prediction substeps. Retain an 8-event MHE default and test 16 if needed. Changing MHE weights to make the controller aggressive would confound estimation with economic tuning.

Example of a specified productive roughing range with a larger initial depth:

```bash
python -m scripts.MPC.phase_study roughing results/econ_productive --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 2000 --depth 1 --min-depth 1 --max-depth 3 --count 400 --horizon 40 --block 4
```

Example more restrictive finishing vibration target:

```bash
python -m scripts.MPC.phase_study finishing results/econ_quality --points .83 .2 .83 .83 .42 .2 .42 .83 --rpm 2000 --depth .1 --displacement-ref-mm .1 --speed-weight .1 --count 160 --horizon 12 --block 2
```

Vary one weight at a time, for example K_R=0.5,1,2; K_w=0.25,0.5,1 for roughing; K_ω=0.005,0.025,0.1. Keep the references, cap, floor, rate limits, grid, initial operating point and uncertainty streams fixed during each comparison. Check MRR, minimum and travel-weighted mean depth, peak/limit, safety stops, RMS, duration, and effort. Choose the largest reliable productivity compatible with the required vibration/quality constraints. Repeat selected designs under the same Monte Carlo scenarios using the existing --replicas option. Do not pool different weights into one ensemble.

The inherited spindle slew of 20000 rad/s² is approximately 190986 rpm/s. This is very fast and requires actuator validation. The depth rate permits only about 0.00375 mm per encoder interval at 2000 rpm, decreasing as speed increases. Moving from 0.1 to 3 mm would require at least 0.145 s at 20 mm/s, even without vibration effects. A short run therefore cannot establish steady-state productivity. Use known machine-specific rate limits rather than increasing the rate to achieve a desired result. These are sampled command constraints, not actuator dynamics or measured power/energy.

## Output and acceptance

Open the index.html in each output folder. New figures are open_productivity.png, closed_productivity.png and objective_components.png (closed only). They show interval nominal MRR, running physical-time MRR, axial depth, travel-weighted depth, predicted horizon MRR and all weighted cost terms. The six-column economics array contains signed MRR term, vibration including terminal term, speed term, move term, slack term and predicted horizon physical MRR in mm³/s. The first five columns sum to the reported NMPC objective. Older archives can replot their measured productivity metrics, while cost breakdown needs a new run.

summary.json records resolved settings, depth bounds, min_applied_depth_mm, travel_weighted_depth_mm, nominal_depth_floor_met and nominal_productive_pass_complete. The last flag requires actual simulated pass termination with the depth floor satisfied. 'budget' is a requested short run, not pass completion. The volume is nominal swept volume and the metrics cannot establish stock removal when chip contact is lost or stock is already removed. A full pass at the default 900 mm nominal travel and .2 mm/tooth requires around 180000 encoder intervals, and may be computationally expensive.

Use physically appropriate sensor positions, actuator limits, material/stock cap and finish requirements before publication. Real-time solution feasibility remains unresolved, and model-predicted safety alone does not establish real-world safety.
