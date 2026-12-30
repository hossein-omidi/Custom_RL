#!/usr/bin/env python3
"""Read-only diagnostic campaign for Custom_RL / essential-chnage (path reward).

Put this file in the repository root. Run with the actual training environment.
No patch, controller replacement, or mocked dependencies. Produces a ZIP even
if a check fails. Short runs are diagnostics, not controller validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(var, '1')
os.environ.setdefault('MPLBACKEND', 'Agg')


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--out', type=Path, help='New output folder; default results/PPO_Diagnosis_<timestamp>')
    p.add_argument('--mode', choices=['both', 'roughing', 'finishing'], default='both')
    p.add_argument('--training', choices=['none', 'smoke', 'pilot'], default='smoke',
                   help='smoke: short administrative caps; pilot: actual pass and configured cap')
    p.add_argument('--encoder', choices=['config', 'mlp', 'stack', 'gru', 'all'], default='config')
    p.add_argument('--steps', type=int, default=300, help='Environment intervals per scripted trajectory')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44], help='Physical test seeds')
    p.add_argument('--training-seeds', type=int, nargs='+', default=[0], help='Independent PPO seeds')
    p.add_argument('--pilot-timesteps', type=int, default=49152)
    p.add_argument('--full-open', action='store_true', help='Additionally run constant commands up to actual pass/cap')
    p.add_argument('--runtime-only', action='store_true', help='Only probe import order, numerical libraries and trainer; no simulation or training')
    p.add_argument('--_worker', choices=['roughing','finishing'], help=argparse.SUPPRESS)
    p.add_argument('--_parent-native-failed', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.steps < 20 or a.pilot_timesteps < 1 or any(s < 0 for s in a.seeds + a.training_seeds):
        p.error('steps >= 20, positive pilot-timesteps and nonnegative seeds required')
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.training_seeds)) != len(a.training_seeds):
        p.error('Seeds must be unique')
    return a


def clean(obj):
    if hasattr(obj, 'tolist'):
        return clean(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): clean(v) for k,v in obj.items()}
    if isinstance(obj, (tuple,list)):
        return [clean(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj,float) and not math.isfinite(obj):
        return None
    return obj


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=2, allow_nan=False), encoding='utf-8')


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        if fields:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            w.writerows(clean(rows))


def near(a, b, name, atol=1e-10, rtol=1e-9):
    if not np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=False):
        raise AssertionError(f'{name}: actual={a}, expected={b}')


class Campaign:
    def __init__(self, root, out, worker=None):
        self.root, self.out = root, out
        self.worker = worker
        self.status, self.metrics, self.convergence = [], [], []
    def note(self, name, status, detail=''):
        self.status.append(dict(check=name, status=status, detail=str(detail)))
        print(f'[{status}] {name}: {detail}', flush=True)
        if self.worker:
            self.checkpoint()
        else:
            dump(self.out/'checks.json', self.status)
    def checkpoint(self):
        if self.worker:
            path=self.out/f'worker_{self.worker}_state.json'
            temp=path.with_suffix('.tmp')
            dump(temp,{'status':self.status,'metrics':self.metrics,'convergence':self.convergence})
            temp.replace(path)
    def run(self, name, fn):
        print(f'Running {name}...', flush=True)
        try:
            result = fn()
            self.note(name, 'PASS', 'Executed without assertion or exception')
            return result
        except Exception as e:
            (self.out/'logs').mkdir(exist_ok=True)
            (self.out/'logs'/f'{name}.exception.txt').write_text(traceback.format_exc(), encoding='utf-8')
            self.note(name, 'FAIL', f'{type(e).__name__}: {e}')
            return None
    def cmd(self, name, argv):
        print(f'Running {name}: {subprocess.list2cmdline(list(map(str,argv)))}', flush=True)
        path = self.out/'logs'/f'{name}.log'; path.parent.mkdir(exist_ok=True)
        start = time.perf_counter()
        # Stream unbuffered output and preserve it even for a fatal native abort.
        with path.open('w', encoding='utf-8') as f:
            f.write(json.dumps(list(map(str, argv)))+'\n'); f.flush()
            child = subprocess.Popen(list(map(str,argv)), cwd=self.root, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                     errors='replace', env={**os.environ,'PYTHONUNBUFFERED':'1'})
            try:
                for line in child.stdout:
                    f.write(line); f.flush()
                    if self.worker or name.startswith('worker_') or name=='runtime_probe':
                        print(line.rstrip(),flush=True)
                rc=child.wait()
            except BaseException:
                child.terminate(); child.wait(); raise
        log=path.read_text(encoding='utf-8',errors='replace')
        reason='; OpenMP runtime conflict' if ('OMP: Error #15' in log or 'libiomp5md.dll already initialized' in log) else ''
        self.note(name, 'PASS' if rc==0 and not reason else 'FAIL',
                  f'exit {rc}; {time.perf_counter()-start:.1f}s; {path.name}{reason}')
        return rc if rc!=0 or not reason else 1
    def finish(self):
        table(self.out/'trajectory_summary.csv', self.metrics)
        table(self.out/'resolution_summary.csv', self.convergence)
        table(self.out/'checks.csv', self.status)
        # Do not declare long-training readiness from finite diagnostic cases.
        result = 'BLOCKED: inspect failed checks' if any(x['status']=='FAIL' for x in self.status) else 'No executed check failed; inspect warnings, physical performance and coverage before long training'
        dump(self.out/'diagnosis.json', {'result':result, 'checks':self.status, 'trajectory_count':len(self.metrics), 'qualification':'No experimental or full-pass learned-policy validation is implied by smoke runs.'})
        archive = shutil.make_archive(str(self.out), 'zip', root_dir=self.out)
        print(f'\n{result}\nUpload this ZIP: {archive}', flush=True)


def provenance(c, a):
    versions = {}
    for name in ('numpy','scipy','gymnasium','stable-baselines3','torch','pytest','matplotlib','PyYAML','pandas','tensorboard'):
        try: versions[name] = md.version(name)
        except md.PackageNotFoundError: versions[name] = None
    def git(*args):
        try: return subprocess.check_output(['git', *args], cwd=c.root, stderr=subprocess.STDOUT, text=True).strip()
        except (OSError, subprocess.CalledProcessError) as e: return str(e)
    dump(c.out/'provenance.json', {'arguments':vars(a),'python':sys.version,'platform':sys.platform,'versions':versions,
         'commit':git('rev-parse','HEAD'),'branch':git('branch','--show-current'),'status':git('status','--short')})
    # Only application source needed for diagnosis; no credentials, .git or unrelated files.
    files = [c.root/'configs'/f'{name}.yaml' for name in ('base','roughing','finishing')]
    files += [f for f in (c.root/'custom_rl').rglob('*.py') if not any(
        token in str(f.relative_to(c.root)).lower() for token in ('nmpc','mpc','mhe','phase_domain'))]
    files += [c.root/'scripts'/x for x in ('experiment.py','experiment_contract.py','train_ppo_unified.py','eval_policy.py','plot_results.py','ppo_reliability.py','check_ppo_resolution.py')]
    files += list((c.root/'tests').glob('test_ppo*.py')) + [c.root/'tests/test_env_checker.py', c.root/'tests/test_pipeline_contracts.py', c.root/'verification/test_integrated_plate.py']
    hashes = {}
    for f in files:
        if f.is_file():
            rel=f.relative_to(c.root); dest=c.out/'source'/rel; dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(f,dest); hashes[str(rel)] = hashlib.sha256(f.read_bytes()).hexdigest()
    dump(c.out/'source_hashes.json', hashes)
    shutil.copy2(Path(__file__).resolve(), c.out/'diagnose_ppo.py')
    print('Versions:', versions, flush=True)


def resolve(root, mode):
    # Use the exact trainer/orchestrator configuration resolution; no duplicate defaults.
    from experiment import _load_experiment_config, _flatten_train_cfg, _config_to_train_argv
    import train_ppo_unified as trainer
    cfg = _load_experiment_config(root/'configs'/f'{mode}.yaml')
    argv = _config_to_train_argv(_flatten_train_cfg(cfg), argparse.Namespace())
    old = sys.argv
    try:
        sys.argv = argv[1:]
        args = trainer._parse_args()
        trainer._resolve_mode_defaults(args); trainer._validate_args(args)
        kw = trainer._build_env_kwargs(args)
    finally: sys.argv=old
    return cfg, args, kw


def make(args, kw, **over):
    from custom_rl.envs.registration import gym_make_plate
    return gym_make_plate(args.env_id, **{**kw, **over})


def expected_reward(f, info, previous, done=False, cap=False):
    """Independent formula for the latest path-weighted objective, no legacy gates."""
    s=float(info['omega_rad_s'])/f.omega_max
    d=float(info['ap_mm'])/f.ap_max if f.control_ap else 1.
    prog=float(info['pass_step_progress'])
    mw=np.mean((np.array(info['w_sensor'])/f.w_scale)**2)
    mv=np.mean((np.array(info['wdot_sensor'])/f.wdot_scale)**2)
    delta=0.
    if previous is not None:
        delta=((info['omega_rad_s']-previous[0])/(f.omega_max-f.omega_min))**2
        if f.control_ap: delta+=((info['ap_mm']-previous[1])/(f.ap_max-f.ap_min))**2
    comp={'productivity_scaled':prog*f.productivity_weight*s*d,
          'vibration_w_cost_scaled':prog*f.w_weight*mw,
          'vibration_wdot_cost_scaled':prog*f.wdot_weight*mv,
          'omega_cost_scaled':prog*f.omega_cost_weight*s*s,
          'move_cost_scaled':prog*f.move_weight*delta,
          'terminal_adjustment':f.pass_completion_bonus if done and info.get('pass_completed',False) else (-f.termination_penalty if done else 0.)}
    return comp['productivity_scaled']-sum(comp[k] for k in ('vibration_w_cost_scaled','vibration_wdot_cost_scaled','omega_cost_scaled','move_cost_scaled'))+comp['terminal_adjustment'], comp


def check_contract(c, mode, args, kw):
    env=make(args,kw)
    try:
        p,f=env.unwrapped.plant,env.unwrapped.reward_fn
        if not f.path_reward or f.productivity_gate_enabled or f.pass_rate_weight not in (0,None) or f.running_reward_scale != 1:
            raise AssertionError('Current config is not the proposed path reward')
        for key in ('alive_bonus','action_weight','negative_ap_weight','ap_action_weight','failure_progress_penalty_weight','truncation_penalty'):
            near(getattr(f,key),0,key)
        if f.w_clip is not None or f.wdot_clip is not None or not f.require_physical_info:
            raise AssertionError('Path reward should use unclipped physical signals')
        for k in ('omega_min','omega_max','ap_min','ap_max','ae_default','control_ap'):
            near(getattr(f,k),getattr(p,k),k)
        obs,info=env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert env.action_space.shape == ((2,) if mode=='roughing' else (1,))
        dt=float(args.dt)*args.n_substeps; delay=2*np.pi/p.N/p.omega_max
        slow=p._pass_feed_end_m/p._feed_rate_from_omega(p.omega_min)
        assert args.dt < delay and args.dt*max(p.omega_vec)<2*np.sqrt(2)
        details={'sensor_points':p.sensor_points,'n_sensors':p.n_sensors,'omega_limits_rad_s':[p.omega_min,p.omega_max],
                 'depth_bounds_mm':[p.ap_min,p.ap_max],'randomize_ap':p.randomize_ap,'w_limit_m':p.w_limit,'pass_length_m':p._pass_length_m,
                 'max_episode_seconds':args.max_episode_steps*dt,'slow_pass_seconds':slow,'min_delay_s':delay,'max_delay_s':2*np.pi/p.N/p.omega_min,
                 'rk4_modal_step_max':args.dt*max(p.omega_vec),'controller_interval_s':dt*args.controller_hold_env_steps,
                 'gamma':args.gamma,'gae_lambda':args.gae_lambda,
                 'discount_e_fold_s':-dt*args.controller_hold_env_steps/math.log(args.gamma) if args.gamma<1 else None,
                 'GAE_e_fold_s':-dt*args.controller_hold_env_steps/math.log(args.gamma*args.gae_lambda) if args.gamma*args.gae_lambda<1 else None,
                 'rollout_seconds_per_env':args.n_steps*dt*args.controller_hold_env_steps,
                 'rollout_size':args.n_steps*args.n_envs,'batch_size':args.batch_size,
                 'target_kl':args.target_kl,'clip_range':args.clip_range,'final_clip_range':args.final_clip_range,
                 'log_std_init':args.log_std_init,'reward':{k:v for k,v in vars(f).items() if k!='last_reward_terms'},'resolved_env_kwargs':kw}
        dump(c.out/mode/'effective_settings.json', details)
        if args.max_episode_steps*dt < slow: c.note(mode+'_coverage','WARN','Configured cap shorter than slowest planned pass')
        if mode=='finishing' and not p.randomize_ap: c.note(mode+'_depth','WARN','Finishing depth is not randomized under current configuration')
        if args.controller_hold_env_steps>1: c.note(mode+'_hold','WARN','Diagnostics record every base interval; native smoke tests exercise actual controller hold.')
        return details
    finally: env.close()


def reward_grid(c,mode,args,kw):
    env=make(args,kw)
    try:
        p,f=env.unwrapped.plant,env.unwrapped.reward_fn
        env.reset(seed=42); x=env.unwrapped._state.copy()
        speeds=np.linspace(p.omega_min,p.omega_max,7)
        depths=np.linspace(p.ap_min,p.ap_max,7) if p.control_ap else [p.ap_min,(p.ap_min+p.ap_max)/2,p.ap_max]
        rows=[]
        # Fixed sensor amplitude, signed alternating channels: test the actual reward class.
        for om in speeds:
            for ap in depths:
                for frac in (0.,.033333333,.333333333,1.):
                    for move in (False,True):
                        n=p.n_sensors; w=np.full(n,frac*p.w_limit); v=np.full(n,frac*.5)
                        prev=(p.omega_min,p.ap_min) if move else (om,ap)
                        info=dict(omega_rad_s=om,ap_mm=ap,ae_mm=p.ae_default,w_sensor=w,wdot_sensor=v,
                                  pass_step_progress=.001,pass_progress=.25,previous_cut_command=prev)
                        u=np.zeros(env.action_space.shape)
                        actual=f(0.,x,u,x,False,False,info)
                        exp,terms=expected_reward(f,info,prev)
                        near(actual,exp,'synthetic reward')
                        for k,vv in terms.items(): near(f.last_reward_terms[k],vv,k)
                        rows.append(dict(rpm=om*30/np.pi,depth_mm=ap,w_m=w[0],v_m_s=v[0],large_move=move,actual=actual,expected=exp,**terms))
        table(c.out/mode/'reward_grid.csv',rows)
        info=dict(omega_rad_s=p.omega_max,ap_mm=p.ap_max,ae_mm=p.ae_default,w_sensor=np.zeros(p.n_sensors),wdot_sensor=np.zeros(p.n_sensors),pass_step_progress=.001,pass_progress=.25,previous_cut_command=None)
        terminals=[]
        for name,end,cap,success in [('running',False,False,False),('pass_completed',True,False,True),('unproductive_pass',True,False,False),('excessive_sensor_displacement',True,False,False),('time_limit_truncated',False,True,False)]:
            z=dict(info,termination_reason=name,pass_completed=success); val=f(0.,x,u,x,end,cap,z); exp,terms=expected_reward(f,z,None,end,cap); near(val,exp,name); terminals.append(dict(reason=name,reward=val,**terms))
        table(c.out/mode/'terminal_reward.csv',terminals)
        for bad in ('w_sensor','wdot_sensor','omega_rad_s','pass_step_progress'):
            z=dict(info);z[bad]=np.nan
            try: f(0.,x,u,x,False,False,z)
            except (ValueError,FloatingPointError,KeyError): pass
            else: raise AssertionError('Nonfinite input not rejected: '+bad)
        # Verify instantaneous sensor cost is not silently replaced by interval RMS.
        z=dict(info,interval_sensor_mean_square=[1.,1.],interval_cost_mean_square=[1.,1.])
        near(f(0.,x,u,x,False,False,z),expected_reward(f,z,None)[0],'instantaneous reward')
        z=dict(info,pass_step_progress=0.)
        near(f(0.,x,u,x,False,False,z),0.,'zero progress')
        # Exact nominal path-return accounting with partial last interval and physical-time discount.
        # Each synthetic segment covers equal physical distance. Constant u within a segment.
        gamma=args.gamma**(1/args.controller_hold_env_steps); dt=args.dt*args.n_substeps
        def ideal(name, segments):
            vol=elapsed=ret=disc=0.; count=0; previous=None
            for idx,(om,ap) in enumerate(segments):
                length=p._pass_length_m/len(segments); feed=p._feed_rate_from_omega(om)
                step=feed*dt; n=max(1,math.ceil(length/step-1e-9)); last=max(0.,length-(n-1)*step)
                z=dict(info,omega_rad_s=om,ap_mm=ap,pass_step_progress=step/p._pass_length_m,previous_cut_command=previous)
                first,_=expected_reward(f,z,previous); regular,_=expected_reward(f,z,(om,ap));
                z['pass_step_progress']=last/p._pass_length_m
                final,_=expected_reward(f,z,previous if n==1 else (om,ap))
                if n==1: ret+=final; disc+=gamma**count*final
                else:
                    ret+=first+(n-2)*regular+final
                    geom=(gamma*(1-gamma**(n-2))/(1-gamma)) if gamma!=1 else n-2
                    disc+=gamma**count*(first+geom*regular+gamma**(n-1)*final)
                count+=n; vol+=1000*length*p.ae_default*ap; elapsed+=length/feed; previous=(om,ap)
            qualified=vol/(1000*p._pass_length_m*p.ae_default)>=p.ap_productive_target*(1-1e-9)
            terminal=f.pass_completion_bonus if qualified else -f.termination_penalty
            return dict(policy=name,segments=str([(float(o*30/np.pi),float(d)) for o,d in segments]),nominal_volume_mm3=vol,seconds=elapsed,mean_mrr_mm3_s=vol/elapsed,undiscounted=ret+terminal,discounted=disc+gamma**(count-1)*terminal,qualified=qualified)
        ap=max(p.ap_min,min(1.,p.ap_max)); mid=(p.omega_min+p.omega_max)/2
        ideal_rows=[ideal('constant_'+str(round(o*30/np.pi)),[(o,ap)]) for o in speeds]
        ideal_rows += [ideal('mixed_equal_distance_low_high',[(p.omega_min,ap),(p.omega_max,ap)]),ideal('constant_mid_speed',[(mid,ap)])]
        if p.control_ap:
            if p.ap_min==0: ideal_rows.append(ideal('zero_depth',[(mid,0.)]))
            ideal_rows.append(ideal('max_depth',[(mid,p.ap_max)]))
        # Same volume / same distance: quantify objective rankings separately
        # from actual throughput; the mixed-speed schedule is hypothetical.
        # Compare equal-volume schedules with a lower constant speed
        # between the mixed schedule's harmonic and arithmetic mean.
        harmonic=2/(1/p.omega_min+1/p.omega_max)
        alternative=ideal('constant_between_harmonic_and_arithmetic', [((harmonic+mid)/2,ap)])
        ideal_rows.append(alternative)
        pair=[ideal_rows[7],alternative]
        dump(c.out/mode/'ideal_pair_comparison.json', {
            'cases':pair, 'same_volume':bool(np.isclose(pair[0]['nominal_volume_mm3'],pair[1]['nominal_volume_mm3'])),
            'higher_undiscounted_reward':max(pair,key=lambda x:x['undiscounted'])['policy'],
            'higher_discounted_reward':max(pair,key=lambda x:x['discounted'])['policy'],
            'higher_physical_mean_mrr':max(pair,key=lambda x:x['mean_mrr_mm3_s'])['policy'],
            'qualification':'Ideal stable trajectories with equal distance segments; not actual plant responses.'})
        table(c.out/mode/'ideal_path_economics.csv',ideal_rows)
        # Findings are review evidence rather than additional arbitrary reward constraints.
        return rows
    finally: env.close()


def replay(c,mode,args,kw,name,seed,command,steps,*,line=None,depth=None,substeps=None,noise=False,regen=True,extra=None):
    """Run real registered environment; record every base interval, no hidden clipping."""
    nsub=args.n_substeps if substeps is None else substeps
    dt=args.dt*args.n_substeps/nsub
    over={'dt':dt,'n_substeps':nsub,'max_episode_steps':steps}
    if not noise: over.update(dynamics_uncertainty_std=0.,obs_noise_std=0.,process_noise_std=0.)
    over.update(extra or {})
    env=make(args,kw,**over); rows=[]; start=time.perf_counter()
    try:
        p,f=env.unwrapped.plant,env.unwrapped.reward_fn
        if not regen:
            from verification.open_loop_response_suite import disable_regeneration
            disable_regeneration(p)
        options={}
        if line is not None: options['y0']=line
        if depth is not None and not p.control_ap: options['ap']=depth
        obs,initial=env.reset(seed=seed,options=options)
        assert env.observation_space.contains(obs)
        previous=None; prior_vol=prior_progress=prior_phase=prior_feed=0.; prior_time=0.
        last_decision=None
        for k in range(steps):
            if k%args.controller_hold_env_steps==0:
                last_decision=np.asarray(command(k,p),dtype=np.float64)
            u=last_decision
            obs,r,done,cap,info=env.step(u)
            assert not (done and cap)
            assert env.observation_space.contains(obs), 'Observation violates declared space'
            if info.get('termination_reason')=='invalid_state': raise FloatingPointError('Invalid numerical state')
            om,ap=float(info['omega_rad_s']),float(info['ap_mm'])
            near(om,p.omega_min+.5*(np.clip(u[0],-1,1)+1)*(p.omega_max-p.omega_min),'physical omega')
            target_ap=p.ap_min+.5*(np.clip(u[1],-1,1)+1)*(p.ap_max-p.ap_min) if p.control_ap else initial['ap_fixed_mm']
            near(ap,target_ap,'physical depth')
            expected,comp=expected_reward(f,info,previous,done,cap)
            near(r,expected,'environment reward')
            for key,v in comp.items(): near(info['reward_terms'][key],v,key)
            t=float(info['t']); h=t-prior_time
            near(h,dt*nsub,'environment clock')
            phase=float(info['spindle_phase_rad'])
            near(phase-prior_phase,om*h,'accepted spindle phase',atol=2e-9)
            feed=float(info['feed_distance_m'])
            near(feed-prior_feed,p._feed_rate_from_omega(om)*h,'accepted feed',atol=2e-10)
            prog=float(info['pass_progress']); dp=float(info['pass_step_progress'])
            near(prog-prior_progress,dp,'pass progress increment',atol=2e-10)
            volume=float(info['nominal_removed_volume_mm3'])
            near(volume-prior_vol,1000*p._pass_length_m*dp*p.ae_default*ap,'nominal volume increment',atol=1e-7)
            w=np.asarray(info['w_sensor']); v=np.asarray(info['wdot_sensor'])
            ms=np.asarray(info['interval_sensor_mean_square']); peak=float(info['max_displacement_m'])
            assert np.isfinite([r,t,om,ap,dp,volume,peak,*w,*v,*ms]).all() and np.all(ms>=0)
            assert peak>=max(abs(w))-1e-12
            if 'force_time_s' in info: near(info['force_time_s'],t,'endpoint force time',atol=2e-9)
            if 'interval_cost_mean_square' in info:
                near(info['interval_cost_mean_square'],ms,'unclipped RMS consistency',atol=1e-14)
            if f.move_weight:
                if previous is None: assert info['previous_cut_command'] is None
                else: near(info['previous_cut_command'],previous,'previous applied command')

            if peak>=p.w_limit:
                assert done and info.get('termination_reason')=='excessive_sensor_displacement', 'Safety peak not terminating'
            if cap: assert info.get('termination_reason')=='time_limit_truncated', 'Unexpected truncation'
            row=dict(step=k+1,t_s=t,interval_s=h,spindle_phase_rad=phase,feed_m=feed,cutter_x_m=info['cutter_x'],pass_progress=prog,dp=dp,
                     omega_rad_s=om,rpm=om*30/np.pi,ap_mm=ap,volume_mm3=volume,nominal_mrr_mm3_s=p.ae_default*ap*1000*p._feed_rate_from_omega(om),
                     reward=r,expected_reward=expected,w_ms_m2=ms[0],v_ms_m2_s2=ms[1],endpoint_w_ms_m2=np.mean(w*w),endpoint_v_ms_m2_s2=np.mean(v*v),
                     peak_m=peak,requested_action_outside_bounds=bool(np.any(np.abs(u)>1)),terminated=bool(done),truncated=bool(cap),reason=info.get('termination_reason','running'),
                     **comp)
            row.update({f'w{i}_m':float(z) for i,z in enumerate(w)})
            row.update({f'v{i}_m_s':float(z) for i,z in enumerate(v)})
            row.update({f'observation_{i}':float(z) for i,z in enumerate(np.asarray(obs).ravel())})
            row.update({f'requested_action_{i}':float(z) for i,z in enumerate(u)})
            row.update({f'modal_{i}':float(z) for i,z in enumerate(info['x_modal'])})
            for key in ('force_time_s','mean_chip_mm','max_chip_mm'):
                if key in info: row[key]=float(info[key])
            if 'F_total_N' in info:
                row.update({f'F_total_{i}_N':float(z) for i,z in enumerate(np.asarray(info['F_total_N']).ravel())})
            rows.append(row)
            previous=(om,ap); prior_vol=volume;prior_progress=prog;prior_phase=phase;prior_feed=feed;prior_time=t
            if done or cap: break
        result=summarize(rows,p,args,mode,name,seed,dt,initial,time.perf_counter()-start,regen)
        c.metrics.append(result)
        c.checkpoint()
        return rows
    finally:
        table(c.out/mode/'traces'/f'{name}_seed{seed}.csv',rows)
        env.close()


def summarize(rows,p,args,mode,name,seed,dt,initial,wall,regen):
    if not rows: raise AssertionError('Empty trajectory')
    last=rows[-1]; t=last['t_s']; h=np.array([r['interval_s'] for r in rows]); n=len(rows)
    def arr(k): return np.array([r[k] for r in rows],float)
    def rms(k): return float(np.sqrt(np.dot(h,arr(k))/t))
    def weighted(k): return float(np.dot(h,arr(k))/t)
    def tv(k,scale):
        diff=np.diff(arr(k)[::args.controller_hold_env_steps])/scale
        return float(np.abs(diff).sum()), float(np.sqrt(np.mean(diff**2))) if diff.size else 0.
    omtv,omr=tv('omega_rad_s',p.omega_max-p.omega_min); aptv,apr=tv('ap_mm',p.ap_max-p.ap_min)
    gamma=args.gamma**(1/args.controller_hold_env_steps)
    return dict(mode=mode,scenario=name,seed=seed,dt_s=dt,env_steps=n,physical_seconds=t,wall_seconds=wall,steps_per_wall_second=n/max(wall,1e-12),
                final_reason=last['reason'],pass_completed=last['reason']=='pass_completed',progress=last['pass_progress'],line_m=initial['y_cutter'],
                initial_episode_ap_mm=initial.get('ap_fixed_mm'),regeneration=regen,nominal_volume_mm3=last['volume_mm3'],
                mean_mrr_mm3_s=last['volume_mm3']/t,path_weighted_nominal_rate=float(np.dot(arr('dp'),arr('nominal_mrr_mm3_s'))/max(arr('dp').sum(),1e-30)),
                w_rms_m=rms('w_ms_m2'),v_rms_m_s=rms('v_ms_m2_s2'),endpoint_w_rms_m=rms('endpoint_w_ms_m2'),endpoint_v_rms_m_s=rms('endpoint_v_ms_m2_s2'),
                peak_m=float(arr('peak_m').max()),limit_m=p.w_limit,mean_rpm=weighted('rpm'),mean_ap_mm=weighted('ap_mm'),zero_depth_fraction=float(np.mean(arr('ap_mm')<=1e-10)),
                requested_action_clipping_fraction=float(arr('requested_action_outside_bounds').mean()),rpm_saturation_fraction=float(np.mean(np.isclose(arr('omega_rad_s'),p.omega_min)|np.isclose(arr('omega_rad_s'),p.omega_max))),
                depth_saturation_fraction=float(np.mean(np.isclose(arr('ap_mm'),p.ap_min)|np.isclose(arr('ap_mm'),p.ap_max))) if p.control_ap else None,
                normalized_rpm_tv=omtv,normalized_depth_tv=aptv,rms_rpm_move=omr,rms_depth_move=apr,episode_return=float(arr('reward').sum()),discounted_return=float(np.dot(arr('reward'),gamma**np.arange(n))),
                **{k:float(arr(k).sum()) for k in ('productivity_scaled','vibration_w_cost_scaled','vibration_wdot_cost_scaled','omega_cost_scaled','move_cost_scaled','terminal_adjustment')})


def physical(c,mode,args,kw,a):
    seed=a.seeds[0]; dt=args.dt*args.n_substeps
    e=make(args,kw);p=e.unwrapped.plant
    try:
        minrpm,maxrpm=p.omega_min*30/np.pi,p.omega_max*30/np.pi; amin,amax=p.ap_min,p.ap_max; ctl=p.control_ap
        # Test three representative lines (clipped to the configured valid range).
        lines=[float(np.clip(p.L2*f,p.y0_min,p.y0_max)) for f in (.2,.5,.8)]
    finally:e.close()
    rpm=lambda n: float(np.clip(n,minrpm,maxrpm)); dep=lambda d: float(np.clip(d,amin,amax))
    def action(r,d):
        return np.array([2*(rpm(r)-minrpm)/(maxrpm-minrpm)-1]+([2*(dep(d)-amin)/(amax-amin)-1] if ctl else []))
    def constant(r,d):return lambda k,p: action(r,d)
    def variable(k,p):
        t=k*dt
        return action(2200+1000*math.sin(2*math.pi*10*t),1.5+.5*math.sin(2*math.pi*7*t))
    def alternating(k,p):return action(1500 if (k//args.controller_hold_env_steps)%2==0 else 2900,1 if (k//args.controller_hold_env_steps)%2==0 else 2)
    cases=[('low_speed',400,1),('regenerative_800',800,1),('reference',2200,1),('high_speed',4000,1)]
    if ctl: cases += [('heavy_6mm',2000,6),('heavy_12mm',4000,12),('zero_cut',2200,0)]
    else: cases += [('upper_depth',2000,amax)]
    def trial(name,r,d,**opts):
        return replay(c,mode,args,kw,name,seed,constant(r,d),a.steps,line=lines[0],depth=dep(d),**opts)
    for name,r,d in cases:
        if name=='zero_cut' and amin>0: continue
        c.run(mode+'_'+name,lambda name=name,r=r,d=d:trial(name,r,d))
    c.run(mode+'_no_regeneration',lambda:trial('no_regeneration',800,1,regen=False))
    for idx,line in enumerate(lines):
        c.run(mode+'_modulated_'+str(idx),lambda idx=idx,line=line:replay(c,mode,args,kw,f'modulated_{idx}',seed,variable,a.steps,line=line,depth=dep(1)))
    c.run(mode+'_alternating',lambda:replay(c,mode,args,kw,'alternating',seed,alternating,a.steps,line=lines[0],depth=dep(1)))
    # Resolution study: same physical command clock and line, no disturbance.
    for label,cmd,d in [('modulated',variable,1),('loaded',constant(2000,6 if ctl else amax),6 if ctl else amax),('chatter',constant(800,1),1)]:
        runs={}
        for mul in (1,2,4):
            r=c.run(f'{mode}_{label}_refine{mul}',lambda mul=mul:replay(c,mode,args,kw,f'{label}_refine{mul}',seed,cmd,a.steps,line=lines[0],depth=dep(d),substeps=args.n_substeps*mul))
            if r:runs[mul]=r
        if 4 in runs:
            for mul,rows in runs.items():
                if mul==4:continue
                ref=runs[4]; n=min(len(rows),len(ref)); keys=[k for k in rows[0] if k.startswith('w') and k.endswith('_m') and k[1:-2].isdigit()]
                vkeys=[k for k in rows[0] if k.startswith('v') and k.endswith('_m_s') and k[1:-4].isdigit()]
                def err(keys):
                    x=np.array([[r[k] for k in keys] for r in rows[:n]]); y=np.array([[r[k] for k in keys] for r in ref[:n]])
                    return np.sqrt(np.mean((x-y)**2)),float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30))
                rmse,rel=err(keys);vrmse,vrel=err(vkeys)
                c.convergence.append(dict(mode=mode,case=label,substep_s=args.dt/mul,reference_s=args.dt/4,common_steps=n,
                     w_rmse_m=rmse,w_relative_l2=rel,v_rmse_m_s=vrmse,v_relative_l2=vrel,
                     coarse_reason=rows[-1]['reason'],reference_reason=ref[-1]['reason'],coarse_steps=len(rows),reference_steps=len(ref)))
                if rows[-1]['reason']!=ref[-1]['reason'] or len(rows)!=len(ref) or rel>.05:
                    c.note(f'{mode}_{label}_resolution_{mul}','WARN','Resolution-sensitive end event or >5% common-support displacement L2 difference; inspect before training.')
    # Reset randomization and seed repeat: real environment settings.
    def stochastic():
        e=make(args,kw); resets=[]
        try:
            for s in range(100,132):
                o,i=e.reset(seed=s); o2,i2=e.reset(seed=s)
                near(o,o2,'seeded reset'); near(i['x_modal'],i2['x_modal'],'seeded IC')
                near(i['y_cutter'],i2['y_cutter'],'seeded path')
                if not ctl: near(i['ap_fixed_mm'],i2['ap_fixed_mm'],'seeded depth')
                resets.append(dict(seed=s,y_m=i['y_cutter'],depth_mm=i.get('ap_fixed_mm'),initial_modal_norm=np.linalg.norm(i['x_modal'])))
            table(c.out/mode/'reset_samples.csv',resets)
            if not ctl and kw.get('randomize_ap',False):
                assert len(set(r['depth_mm'] for r in resets))>1
        finally:e.close()
        r1=replay(c,mode,args,kw,'seed_repeat_a',seed,variable,min(a.steps,100),noise=True)
        r2=replay(c,mode,args,kw,'seed_repeat_b',seed,variable,min(a.steps,100),noise=True)
        assert clean(r1)==clean(r2), 'Same seed failed exact replay'
        for s in a.seeds:
            replay(c,mode,args,kw,'stochastic_config',s,constant(2200,1),a.steps,line=None,noise=True)
            replay(c,mode,args,kw,'fixed_scenario_mc',s,constant(2200,1),a.steps,line=lines[0],depth=dep(1),noise=True)
        # Diagnostic approximation to the untrained Gaussian exploration:
        # actual trainer bias + configured std, but without the state-dependent
        # randomly initialized neural network. Not an SB3 policy substitute.
        from train_ppo_unified import _compute_safe_action_bias
        e=make(args,kw)
        try: bias=np.asarray(_compute_safe_action_bias(e.unwrapped.plant,e.action_space.shape[0]))
        finally:e.close()
        dump(c.out/mode/'exploration_settings.json',{'mean':bias,'std':math.exp(args.log_std_init),
             'qualification':'Fixed mean surrogate for initial exploration; actual learned policy evaluated separately.'})
        for s in a.seeds:
            rng=np.random.default_rng(np.random.SeedSequence([s,8127]))
            def explore(k,p): return rng.normal(bias,math.exp(args.log_std_init))
            replay(c,mode,args,kw,'initial_gaussian',s,explore,a.steps,noise=True)
        # Forced noise isolation at a fixed scenario, same process RNG.
        n0=replay(c,mode,args,kw,'noise_off',seed,constant(2200,1),min(a.steps,100),line=lines[0],depth=dep(1),noise=True,extra={'obs_noise_std':0.})
        n1=replay(c,mode,args,kw,'noise_on',seed,constant(2200,1),min(a.steps,100),line=lines[0],depth=dep(1),noise=True,extra={'obs_noise_std':.01})
        keys=[k for k in n0[0] if k.startswith('modal_')]
        assert len(n0)==len(n1);near([[r[k] for k in keys] for r in n0],[[r[k] for k in keys] for r in n1],'measurement noise cannot change scripted physical state')
    c.run(mode+'_stochastic_checks',stochastic)
    # Explicit adversarial terminal cases using a deliberately shortened pass.
    def end_cases():
        e=make(args,kw)
        try: pp=e.unwrapped.plant; end=pp.L1-pp.x0_cutter-pp._pass_feed_start_m; target=pp.ap_productive_target
        finally:e.close()
        # Positive 0.01 mm target. Safety unchanged. Max speed crosses within a few steps.
        endpoint=end-1e-5
        r=replay(c,mode,args,kw,'short_success',seed,constant(maxrpm,max(amin,1,target)),max(10,args.controller_hold_env_steps),line=lines[0],depth=dep(1),extra={'x_pass_end_tol':endpoint})
        assert r[-1]['reason']=='pass_completed'
        near(r[-1]['pass_progress'],1.,'completed pass progress')
        if ctl and amin==0:
            r=replay(c,mode,args,kw,'short_unproductive',seed,constant(maxrpm,0),max(10,args.controller_hold_env_steps),line=lines[0],extra={'x_pass_end_tol':endpoint})
            assert r[-1]['reason']=='unproductive_pass'
        r=replay(c,mode,args,kw,'short_timeout',seed,constant(maxrpm,1),1,line=lines[0],depth=dep(1))
        assert r[-1]['reason']=='time_limit_truncated'
    c.run(mode+'_terminal_contract',end_cases)
    if a.full_open:
        for r,d in [(2200,1),(4000,1)]:
            c.run(mode+'_full_open_'+str(r),lambda r=r,d=d:replay(c,mode,args,kw,f'full_open_{r}',seed,constant(r,d),args.max_episode_steps,line=lines[0],depth=dep(d)))


def train(c,mode,args,a):
    if a.training=='none': c.note(mode+'_training','SKIP','Requested no training'); return
    encoders=[getattr(args,'encoder','mlp')] if a.encoder=='config' else (['mlp','stack','gru'] if a.encoder=='all' else [a.encoder])
    for enc in encoders:
        # Exercise actual experiment->trainer->eval->plot path. Never edit YAML.
        root=c.out/'training'/mode/enc
        if a.training=='smoke':
            workers=2; ns=128; budget=1024; batch=64
            hold=args.controller_hold_env_steps; cap=math.ceil(256/hold)*hold
            settings=['--n-envs',str(workers),'--vec-env','subproc','--start-method','spawn','--device','cpu',
                      '--n-steps',str(ns),'--batch-size',str(batch),'--n-epochs','2','--total-timesteps',str(budget),
                      '--max-episode-steps',str(cap),'--eval-freq','512','--checkpoint-freq','512','--n-eval-episodes','1','--n-episodes','2','--n-mc','2']
        else:
            rollout=args.n_steps*args.n_envs; budget=math.ceil(a.pilot_timesteps/rollout)*rollout
            settings=['--total-timesteps',str(budget),'--eval-freq',str(budget),'--checkpoint-freq',str(budget),'--n-eval-episodes','1','--n-episodes','2','--n-mc','2']
        command=[sys.executable,'scripts/experiment.py','run','--config',f'configs/{mode}.yaml','--output-root',str(root),
                 '--run-name',f'diagnosis_{mode}_{enc}','--encoder',enc,'--history-steps',str(1 if enc=='mlp' else max(2,args.history_steps if args.history_steps>1 else 40)),'--seeds',*map(str,a.training_seeds),'--prefer-final',*settings]
        c.cmd(f'{mode}_{enc}_{a.training}',command)


def plots(c):
    import matplotlib.pyplot as plt
    for mode in ('roughing','finishing'):
        rows=[r for r in c.metrics if r['mode']==mode and ('refine' not in r['scenario'] and 'seed_repeat' not in r['scenario'])]
        if not rows:continue
        fig,ax=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
        for r in rows:
            if r['scenario'].startswith('short_'):continue
            if r['scenario'].startswith('noise_') or r['scenario'] in ('stochastic_config','fixed_scenario_mc','initial_gaussian'):continue
            ax[0].scatter(r['mean_mrr_mm3_s'],1000*r['peak_m'],marker='x' if r['final_reason']=='excessive_sensor_displacement' else 'o')
            ax[0].annotate(r['scenario'],(r['mean_mrr_mm3_s'],1000*r['peak_m']),fontsize=7)
            ax[1].scatter(r['mean_mrr_mm3_s'],r['episode_return'])
            ax[1].annotate(r['scenario'],(r['mean_mrr_mm3_s'],r['episode_return']),fontsize=7)
        ax[0].axhline(1000*rows[0]['limit_m'],ls='--',color='red',label='Safety limit');ax[0].legend()
        for x in ax:x.set_xlabel('Actual mean nominal MRR [mm³/s]');x.grid(alpha=.2)
        ax[0].set_ylabel('Peak accepted-node displacement [mm]');ax[1].set_ylabel('Undiscounted return (unequal duration/support)')
        fig.suptitle(mode+' | scripted diagnostic trajectories — not trained policies')
        fig.savefig(c.out/mode/'diagnostic_tradeoffs.png',dpi=160);plt.close(fig)
        # Sample SD for repeat sets only; never pool across distinct scenarios.
        summary=[]
        for case in ('stochastic_config','fixed_scenario_mc','initial_gaussian'):
            rs=[r for r in c.metrics if r['mode']==mode and r['scenario']==case]
            if not rs:continue
            for key in ('w_rms_m','v_rms_m_s','peak_m','mean_mrr_mm3_s','episode_return','progress','requested_action_clipping_fraction'):
                vals=np.array([r[key] for r in rs])
                summary.append(dict(scenario=case,metric=key,count=len(vals),safety_failures=sum(r['final_reason']=='excessive_sensor_displacement' for r in rs),
                    mean=float(vals.mean()),sample_sd=float(vals.std(ddof=1)) if len(vals)>1 else None))
        table(c.out/mode/'stochastic_descriptive.csv',summary)
        # Physical trajectory plots on individual support (never zero-fill tails).
        names=('reference','regenerative_800','no_regeneration','heavy_12mm' if mode=='roughing' else 'upper_depth','alternating')
        for name in names:
            candidates=[r for r in c.metrics if r['mode']==mode and r['scenario']==name]
            if not candidates:continue
            meta=candidates[0]
            path=c.out/mode/'traces'/f"{name}_seed{meta['seed']}.csv"
            with path.open(encoding='utf-8') as source: trace=list(csv.DictReader(source))
            def values(k):return np.array([float(r[k]) for r in trace])
            t=values('t_s')
            fig,axes=plt.subplots(6,1,figsize=(10,12),sharex=True,constrained_layout=True)
            for key in trace[0]:
                if key.startswith('w') and key.endswith('_m') and key[1:-2].isdigit():
                    axes[0].plot(t,1e3*values(key),label=key[:-2])
                if key.startswith('v') and key.endswith('_m_s') and key[1:-4].isdigit():
                    axes[1].plot(t,values(key),label=key[:-4])
            axes[0].axhline(1e3*meta['limit_m'],color='red',ls='--')
            axes[0].axhline(-1e3*meta['limit_m'],color='red',ls='--')
            axes[0].legend();axes[1].legend()
            axes[2].plot(t,values('rpm'));axes[3].plot(t,values('ap_mm'))
            axes[4].plot(t,values('nominal_mrr_mm3_s'))
            for key in ('productivity_scaled','vibration_w_cost_scaled','vibration_wdot_cost_scaled','omega_cost_scaled','move_cost_scaled','terminal_adjustment'):
                sign=1 if key in ('productivity_scaled','terminal_adjustment') else -1
                axes[5].plot(t,sign*np.cumsum(values(key)),label=key.removesuffix('_scaled'))
            axes[5].plot(t,np.cumsum(values('reward')),color='black',ls='--',label='total')
            axes[5].legend(fontsize=7,ncol=2)
            for ax,label in zip(axes,['Displacement [mm]','Velocity [m/s]','Speed [rpm]','Depth [mm]','Nominal MRR [mm³/s]','Cumulative reward contribution']):
                ax.set_ylabel(label);ax.grid(alpha=.2)
            axes[5].set_xlabel('Physical time [s]')
            fig.suptitle(f"{mode} | {name} | {meta['final_reason']}")
            fig.savefig(c.out/mode/f'{name}_response.png',dpi=140);plt.close(fig)


# Exact native startup order in train_ppo_unified.py (Windows initializes
# scipy.linalg.eigh before torch). Do not import SB3/torch before the trainer.
# The probe includes real numerical calls, not just importing package names.
BOOTSTRAP = """
import os, sys
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / 'scripts'))
print('Loading native trainer first', flush=True)
import train_ppo_unified
import numpy as np
import scipy.linalg
import torch
import stable_baselines3
print('Trainer/SB3 imports successful', flush=True)
assert np.allclose(scipy.linalg.eigh(np.diag([1.,2.]))[0], [1.,2.])
assert torch.allclose(torch.mm(torch.eye(2),torch.eye(2)), torch.eye(2))
print('SciPy eigensolve and Torch CPU matrix product successful', flush=True)
print('NumPy configuration:', flush=True)
np.show_config()
print('Torch threads:',torch.get_num_threads(),flush=True)
try:
    from threadpoolctl import threadpool_info
except ImportError:
    print('threadpoolctl unavailable (optional runtime inventory only)',flush=True)
else:
    import json
    print('Native runtime inventory:',json.dumps(threadpool_info(),indent=2),flush=True)
"""


def configure_paths(root):
    os.chdir(root)
    sys.path.insert(0,str(root))
    sys.path.insert(0,str(root/'scripts'))


def mode_worker(a,root,out):
    # Only this child process imports the scientific stack; the launcher never
    # loads these DLLs and can still collect and zip results if a DLL aborts.
    c=Campaign(root,out,worker=a._worker)
    mode=a._worker
    (out/mode).mkdir(exist_ok=True)
    c.checkpoint()
    try:
        configure_paths(root)
        c.note(mode+'_startup','INFO','Importing native trainer before any SB3/Torch import')
        import train_ppo_unified
        global np
        import numpy as np
        resolved=c.run(mode+'_resolve',lambda:resolve(root,mode))
        if resolved is None:return 1
        cfg,args,kw=resolved
        dump(out/mode/'resolved_config.json',{'config':cfg,'trainer_args':vars(args),'env_kwargs':kw})
        if c.run(mode+'_settings',lambda:check_contract(c,mode,args,kw)) is None:return 1
        c.run(mode+'_reward_formula',lambda:reward_grid(c,mode,args,kw))
        c.run(mode+'_physical_campaign',lambda:physical(c,mode,args,kw,a))
        c.run(mode+'_plots',lambda:plots(c))
        failed=[x for x in c.status if x['status']=='FAIL']
        if failed or (a.training=='pilot' and a._parent_native_failed):
            c.note(mode+'_training_gate','SKIP','Failed mode checks or failed native regression before pilot')
        else:
            if a.training=='smoke' and a._parent_native_failed:
                c.note(mode+'_training_gate','WARN','Smoke only despite native test failure; no long-training approval.')
            c.run(mode+'_training_workflow',lambda:train(c,mode,args,a))
    except Exception as exc:
        c.note(mode+'_fatal','FAIL',f'{type(exc).__name__}: {exc}')
        (out/mode/'fatal_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
    finally:
        c.checkpoint()
    return 1 if any(x['status']=='FAIL' for x in c.status) else 0


def main():
    a=cli(); root=a.repo.resolve()
    if not (root/'scripts/train_ppo_unified.py').is_file():
        raise SystemExit('Place script in repository root or pass --repo PATH')
    out=(a.out or root/'results'/('PPO_Diagnosis_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if a._worker:
        if not a.out or not out.is_dir(): raise SystemExit('Internal worker requires an existing output folder')
        return mode_worker(a,root,out)
    if out.exists(): raise SystemExit(f'Output folder already exists: {out}')
    out.mkdir(parents=True)
    c=Campaign(root,out)
    try:
        provenance(c,a)
        # Do not run in an environment explicitly bypassing duplicate runtime checks.
        if os.environ.get('KMP_DUPLICATE_LIB_OK','').strip().upper() in ('TRUE','1','YES','ON'):
            raise RuntimeError('Remove KMP_DUPLICATE_LIB_OK from your PowerShell environment and rerun; numerical validity cannot be established with this bypass.')
        if c.cmd('runtime_probe',[sys.executable,'-u','-c',BOOTSTRAP])!=0:
            c.note('campaign_gate','SKIP','Native runtime probe failed; fix the Python environment before running physics or PPO.')
            return 1
        if a.runtime_only:
            c.note('campaign_gate','SKIP','Runtime-only requested; simulator and learning not tested.')
            return 0
        tests=['tests/test_ppo_reward_refinement.py','tests/test_env_checker.py','tests/test_ppo_economics_history.py','tests/test_ppo_controller_cadence.py','tests/test_pipeline_contracts.py','tests/test_ppo_package_contract.py','tests/test_ppo_sweep.py','tests/test_sweep_analysis.py','verification/test_integrated_plate.py','verification/test_open_loop_response.py']
        paths=[t for t in tests if (root/t).is_file()]
        for missing in set(tests)-set(paths):
            c.note('existing_test_'+Path(missing).stem,'WARN','Native test file absent from this revision')
        if paths:
            # Bootstrap native libraries in exactly the same order as training
            # before pytest can collect any test which imports torch directly.
            test_boot=BOOTSTRAP+"\nimport pytest\nraise SystemExit(pytest.main(sys.argv[1:]))"
            rc=c.cmd('native_regression',[sys.executable,'-u','-c',test_boot,'-q',*paths])
            native_failed=rc!=0
        else:
            c.note('native_regression','FAIL','No targeted native tests found')
            native_failed=True
        for mode in ('roughing','finishing') if a.mode=='both' else [a.mode]:
            preflight=c.cmd(mode+'_preflight',[sys.executable,'scripts/experiment.py','train','--config',f'configs/{mode}.yaml','--output-root',str(out/'preflight'/mode),'--preflight-only'])
            if preflight:
                c.note(mode+'_worker_gate','SKIP','Native preflight failed')
                continue
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--repo',str(root),'--out',str(out),
                 '--_worker',mode,'--mode',mode,'--training',a.training,'--encoder',a.encoder,
                 '--steps',str(a.steps),'--seeds',*map(str,a.seeds),'--training-seeds',*map(str,a.training_seeds),
                 '--pilot-timesteps',str(a.pilot_timesteps)]
            if a.full_open:cmd.append('--full-open')
            if native_failed:cmd.append('--_parent-native-failed')
            c.cmd('worker_'+mode,cmd)
            state=out/f'worker_{mode}_state.json'
            if state.exists():
                data=json.loads(state.read_text(encoding='utf-8'))
                c.status.extend(data['status']); c.metrics.extend(data['metrics']);c.convergence.extend(data['convergence'])
                dump(out/'checks.json',c.status)
            else:c.note(mode+'_worker_state','FAIL','Worker exited before producing diagnostic state')
    except Exception as exc:
        (out/'fatal_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        c.note('fatal','FAIL',f'{type(exc).__name__}: {exc}')
    finally:
        c.finish()
    return 1 if any(x['status']=='FAIL' for x in c.status) else 0


if __name__=='__main__':
    raise SystemExit(main())
