# Angular NMPC and MHE study (V2)

Base: hossein-omidi/Custom_RL, phase-domain-simulator,
68489b5ae0dc392586501de75c712a51d61efe68. Existing simulator and legacy V4
remain unchanged. The new entry point does not call Gym.step or PPO.
CasADi 3.8.2 with IPOPT was used. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1
before starting Python. Run from project root in the existing simulator environment.

    python -m pip install casadi==3.8.2 matplotlib
    python -m unittest discover -s tests -p "test_phase*.py" -v
    python -m scripts.MPC.phase_study roughing results/R --points .83 .2 .83 .83 .42 .2 .42 .83
    python -m scripts.MPC.phase_study finishing results/F --points .83 .2 .83 .83 .42 .2 .42 .83

Replace the four illustrative x,y pairs in metres with measured sensor locations.
Defaults: 2000 rpm, 0.1 mm, line y=0.2 m, 400 plant steps and 40 events per tooth,
seed 42, 85 intervals. Outputs must use a fresh directory. Available options
include --count, --rpm, --depth, --line, --seed, --noise (m and m/s),
--disturbance (modal acceleration SD per encoder interval), --events, --steps,
--prediction_substeps, --estimation_horizon, --horizon and --block.
All horizons/counts use angular intervals. At 40 events/pitch,
--horizon 40 --block 4 predicts one pitch with ten command blocks. Default
horizon 8 and block 1 are smoke-test settings; check sensitivity including
at least one pitch before research conclusions. The command is recomputed
at each encoder event, even when future predicted commands are blocked.
Move blocking is optional and does not imply real-time execution.

## Mathematical conventions

q and v are physical modal displacement and velocity; prime is d/dtheta.
q'=v/omega and v'=(-2*zeta*wn*v-wn^2*q+(phi*Fz-grad(U))/M+d)/omega.
Modal products/division are componentwise. Restrict the plant's original
coupled membrane energy to the three compliance-selected modes (actual reset
cutter line). q'=v/omega requires no measurement conversion. Angular pitch p
is 2*pi/N. The history boundary is the moving cutter displacement phi^T q.
The scalar axial chip law is h=f_z*sin(angle)+1000*sin(gamma_L)*(wc-wd)
for the axial centre-contact plant. Startup disables regeneration for one pitch.
Chip smoothing epsilon is 1e-5 mm; the smooth edge term approximates
the no-chip zero-force convention. The force coefficients come from the force
module. Engagement is integrated using two Gauss points per engaged insert
per prediction substep, with proper phase wrap and simultaneous inserts.
The resulting angular-averaged force is used by the structural RK4 stages.
This averages angular geometry, not the full nonlinear delayed force.

Chebyshev-Lobatto history solves H_theta=-H_xi/p. Matrix exponentials for
linearly interpolated moving boundary values are precomputed. Intermediate
structural RK stages estimate boundary evolution from the corresponding
provisional state. Only the accepted endpoint updates the reduced history.
This is an approximate coupled transition, not a formal fourth-order DDE
scheme. The isolated delay transfer is checked on 513 frequencies up to the
highest selected natural frequency at minimum spindle speed (threshold .015).
The comparison test exercises the complete transition against a three-mode
phase DDE reference at variable speed/depth and checks prediction refinement.
Full-order reduction, chip smoothing, and large-amplitude contact errors
require separate examination. The default prediction substeps are two;
increase to four/eight for sensitivity checks. The last partial pass uses
a dedicated shorter transition rather than a fictitious full encoder interval.

## MHE and timing

Only y=[w1..4,v1..4] in m and m/s and the preceding applied command enter
estimation; physical model parameters and analytical cutter path are known.
At reset use constant history equal to reconstructed initial cutter displacement.
During collection, reconstruct retained q,v by least squares, shift measured
cutter history using the model's substep transport and cubic Hermite interpolation
of q with its physical velocity divided by the PRECEDING applied spindle speed.
MHE uses n+1 consecutive measurements and n applied inputs, including initial
y0. Its fixed history boundary is reconstructed from older measurements.
It jointly estimates the window's initial q,v and held modal acceleration
residuals by minimizing
    sum_j ||(y_j - Phi_s x_j)/measurement_scale||² + sum_j ||d_j/10||²
where the measurement map is [Phi*q,Phi*v]. Floors for measurement scale
are [2e-6 m,0.002 m/s] (repeat four times), or the configured measurement SD
if larger. The normalized initial state variable is centered on the first
window observation solely for numerical scaling. The first observation is
included once in the objective. Earlier measurements inform the fixed
history; no overlapping fitted successor is treated as an independent prior.
This is a deterministic regularized moving-window estimator with an approximate
sensor-derived history prior, not a Bayesian arrival covariance estimate.
The acceleration scale of 10 m/s² is a tuning parameter, not identified noise.
Do not propagate partial terminal intervals through the estimator.

## NMPC

One model, two control strategies. Roughing optimizes speed and depth;
finishing optimizes speed with known fixed depth. For each substep endpoint
V=mean((w/w_limit)^2)+0.1 mean((v/0.1)^2). The stage value is averaged over
prediction substeps. Minimize sum(V + .03*omega_min/omega + 1000*slack²
- .1*active_fraction*ap/ap_max for roughing), plus .001 times the squared
normalized move at each block boundary, plus final V. Last partial stage
running terms are weighted by the fraction of a nominal event.
This is a phase-weighted quality cost with a separate dimensionless duration
penalty. No PPO reward scaling. Productivity credit represents nominal depth
times phase progress, not verified net material removal. Settings are engineering
starting points and require calibration against unstable runs.

Slew constraints use the preceding nominal event duration dtheta/omega_prev:
20000 rad/s² and 20 mm/s. First move uses one nominal prehistory interval.
These are sampled-command limits, not a physical spindle motor model.
Prediction move blocking holds identical commands within blocks; each change
still uses the preceding one-event allowance (conservative for blocks).
Plant bounds, roughing min depth .01 mm, fixed finishing depth,
|w|/w_limit<=.8+slack at every prediction substep endpoint, 0<=slack<=.2.
The physical plant checks all accepted integration nodes. These constraints
are nominal, not guaranteed robust or continuous limits. The solver stops
on failed optimization/invalid output; no unreported fallback.
Warm-start shifted commands are projected onto physical bounds and sampled
rate constraints; slack initial guesses are obtained by rolling them out.

## Data and metrics

NPZ nodes [rad,s,cutter x m,4 clean w,4 clean v,4 measured w,4 measured v].
Intervals [rad/s,mm,accepted peak m,NMPC s,MHE s,decision s,
MHE displacement residual RMS m,integral mean w² dt,integral mean v² dt,
integral mean w² dtheta,integral mean v² dtheta].
Row k connects nodes k and k+1. NaN residual means no completed MHE solve.
Estimates [4 estimated w,4 estimated v,completed MHE mask] align with nodes.
NaN estimate means no estimate was computed at that endpoint; collection
estimates are available but excluded from MHE-only metrics. Final endpoints
which do not initiate a new decision are intentionally not estimated.
True plant states and physical outputs are confined to evaluation.
The time RMS uses accepted-node trapezoids of four-location mean squares
divided by elapsed time before square rooting. The angular RMS instead divides
the angular integral by phase travel. Both are reported and must not be confused.
MRR is nominal swept volume divided by time, not actual stock removal.
Total variation includes the first move from reference. Solver wall times include
first-solve setup; combined decision time includes warm start/TVPs and MHE.
The fraction exceeding an event interval is diagnostic. The simulated controller
assumes zero computation latency and is currently offline.

sensors.png compares true physical responses; operation.png shows commands,
accepted peak, physical interval duration and MHE residual/solve time;
estimation.png compares measured, clean and fitted channels, only plotting
the completed MHE estimates. Failure reasons and incomplete support appear in
summary.json. Only compare equal phase support for completed runs
(comparable_complete_phase_support). Failed partial numerical intervals are
excluded from integrals and their failure phase is recorded. A solver failure
stops without substitute commands. The paired runs use the same seed; no
population/robustness claims are made. Repeat independent scenarios and
report failure fractions and uncertainty separately before publication.
