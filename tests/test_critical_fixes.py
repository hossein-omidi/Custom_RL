"""Dependency-light regression contracts for the critical repair package.

Run from repository root: python -m unittest discover -s tests -p test_critical_fixes.py -v
These do not replace genuine Gym, do-mpc, physical convergence or solver tests.
"""
import importlib.util
import json
import csv
import math
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


contract = load("audit_contract", "experiment_contract.py")
compare = load("audit_compare", "compare_mpc_rl.py")
spectrum = load("audit_spectrum", "plot_chatter_spectrum.py")
patch = load("audit_patch", "../apply_critical_fixes.py")


def metadata():
    m = {key: 1. for key in compare.META_KEYS}
    m.update(env_id="CustomODEPlateFinish-v0", reward_id="dense", dt=1.e-4,
             n_substeps=2, step_dt=2.e-4, physical_action_high=[420., 2.],
             physical_action_low=[41., 0.], sensor_points_m=[[.83,.2],[.83,.83]])
    return m


def wrap(seed, *, ap=.5, y=.2, initial=None, full=True, cap=420.):
    meta=metadata()
    meta["mpc"]={"effective_omega_max_rad_s":cap, "limit_cutter_w":False,
                 "hard_w_margin":1.0, "safety_guard_enabled":False,
                 "omega_rate_limit_rad_s2":1e7, "ap_rate_limit_mm_s":1e5,
                 "controller_dtheta_rad":0.1, "omega_sampling_cap_enabled":True,
                 "undersampled_mhe_exploratory":False,
                 "mhe_sampling_bypass_requested":False,
                 "restricted_speed_bypass_requested":False}
    summary={"rms_w_m":.001,"max_abs_w_m":.0015,"duration_s":.01,
             "nominal_removed_volume_mm3":50.,"mean_nominal_mrr_mm3_s":5000.,
             "final_feed_progress":.25,"pass_completed":False,
             "spindle_speed_total_variation_rpm":0.,"depth_total_variation_mm":None,
             "rms_force_N":5.,"peak_force_N":7.}
    return {"metadata":meta,"episode":0,"seed":0,"runs":[
        {"mc_index":0,"seed":seed,"scenario_seed":seed,"y_line_m":y,
         "ap_fixed_mm":ap, "reset_options":{"y0":y,"ap":ap},
         "reset_info":{"y_cutter":y,"ap_fixed_mm":ap,"x_modal":initial if initial is not None else [0.01,0.02]},
         "summary":summary if full else {"rms_w_m":.001},
         "times":[0.0002,0.0004],"w_sensor":[[0.001,0.001]]*2,
         "physical_actions":[[200,ap]]*2,
         "termination_reason":"environment_time_limit"}]}


class ConfigContracts(unittest.TestCase):
    def test_deep_plant_reward_noise_propagation(self):
        cfg={"plant":{"rpm_min":400,"rpm_max":4000,"ap_max":12,"w_limit":.003},
             "reward":{"truncation_penalty":425,"pass_completion_bonus":200},
             "noise":{"process_noise_std":0.,"obs_noise_std":0.,
                      "initial_eta_std":1e-7,"dynamics_uncertainty_std":.001,
                      "randomize_y0":True}}
        kwargs=contract.resolve_env_options(cfg)
        self.assertAlmostEqual(kwargs["omega_min"],400*math.pi/30)
        self.assertAlmostEqual(kwargs["omega_max"],4000*math.pi/30)
        self.assertEqual(kwargs["truncation_penalty"],425)
        self.assertEqual(kwargs["pass_completion_bonus"],200)
        self.assertEqual(kwargs["initial_eta_std"],1e-7)
        self.assertEqual(contract.resolve_noise_flags(cfg)["dynamics_uncertainty_std"],.001)

    def test_refuse_unknown_or_colliding_keys(self):
        for cfg in ({"plant":{"rpm_mn":400}},
                    {"plant":{"rpm_min":400,"omega_min":1}},
                    {"reward":"productive"},
                    {"noise":{"process_noise_std":-.3}}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                contract.resolve_env_options(cfg)


class MPCConfigurationContracts(unittest.TestCase):
    def test_installer_actually_installs_mpc_yaml_section(self):
        import yaml
        # Test the *installed* configuration, not a partial reverse-edit of
        # it. The V2 installer inserts an inline reward_id comment, so removing
        # the uncommented text alone cannot recover the original file. That
        # brittle reverse-edit caused the false failure on Windows.
        installed = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
        self.assertEqual(installed["reward_id"], "productive")
        self.assertIsInstance(installed["reward"], dict)
        self.assertIn("mpc", installed)
        self.assertEqual(installed["mpc"]["controller"]["omega_rate"], 20000.0)
        self.assertTrue(installed["mpc"]["safety"]["limit_cutter_w"])

        # Independent source-shaped fixture exercises the one-time updater.
        # It contains both of the actual *unpatched* source anchors. Do not
        # derive it from a post-install file: source transformations are not
        # reversible by deleting an arbitrary selection of new lines.
        original = (
            "output_root: runs/ppo\n"
            "run_name: null\n"
            "# Reward gains / weights (plate_rewards / train REWARD_KWARGS)\n"
            "reward:\n  w_weight: 0.4\n"
        )
        transformed = patch.update_base_config(original)
        generated = yaml.safe_load(transformed)
        self.assertEqual(generated["reward_id"], "productive")
        self.assertEqual(generated["mpc"], installed["mpc"])
        # Explicitly assert the installer refuses a duplicate application.
        with self.assertRaises(ValueError):
            patch.update_base_config(transformed)

    def test_yaml_covers_nmpc_estimator_safety_solver_and_preserves_limits(self):
        import yaml
        conf=yaml.safe_load((ROOT/"configs/base.yaml").read_text())
        argv=contract.resolve_mpc_config_argv(conf["mpc"])
        self.assertIn("--mpc-horizon", argv)
        self.assertIn("--mhe-horizon", argv)
        self.assertIn("--meas-w", argv)
        self.assertIn("--max-iter", argv)
        self.assertIn("--limit-cutter-w", argv)
        self.assertIn("--no-safety-guard", argv)  # original V4 default
        self.assertIn("--omega-sampling-cap", argv)
        self.assertEqual(argv[argv.index("--omega-rate")+1], "20000.0")
        self.assertEqual(argv[argv.index("--ap-rate")+1], "20.0")
        self.assertEqual(argv[argv.index("--hard-w-margin")+1], "0.8")

    def test_mpc_yaml_cannot_silently_add_unknown_or_nonphysical_values(self):
        for cfg in ({"model":{"n_modez":3}}, {"solver":{"max_iter":0}},
                    {"safety":{"hard_w_margin":1.5}},
                    {"estimator":{"meas_w":0.0}},
                    {"model":{"omega_sampling_cap":"false"}}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                contract.resolve_mpc_config_argv(cfg)

    def test_extra_cli_cannot_overwrite_paired_simulation_definition(self):
        for override in (["--dt","0.0001"], ["--plant-override={}"],
                         ["--scenario-manifest","other.csv"],
                         ["--no-randomize-y0"], ["--seeds","7"]):
            with self.subTest(override=override), self.assertRaises(ValueError):
                contract.validate_mpc_passthrough_args(override)
        contract.validate_mpc_passthrough_args(["--dtheta-frac", "0.055"])


class InstallerContracts(unittest.TestCase):
    def test_install_rollback_after_second_replace_failure(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            original=root/"first.py"
            original.write_text("X = 1\n",encoding="utf-8")
            extra_source=root/"second.py"
            extra_source.write_text("Y = 2\n",encoding="utf-8")
            import os
            real_replace = os.replace
            calls = [0]
            def fail_second(src, dst):
                calls[0] += 1
                if calls[0] == 2:
                    raise OSError("simulated filesystem failure")
                return real_replace(src, dst)
            with mock.patch.dict(patch.UPDATERS,
                                 {"first.py":lambda src: src.replace("X = 1", "X = 3"),
                                  "second.py":lambda src: src.replace("Y = 2", "Y = 4")},clear=True), \
                 mock.patch.dict(patch.EXPECTED_GIT_BLOBS,
                                 {"first.py":patch.blob_sha("X = 1\n"),
                                  "second.py":patch.blob_sha("Y = 2\n")},clear=True), \
                 mock.patch.dict(patch.REPLACEMENTS,{},clear=True), \
                 mock.patch("os.replace",side_effect=fail_second):
                with self.assertRaisesRegex(OSError,"simulated filesystem failure"):
                    patch.create(root,apply=True)
            self.assertEqual(calls[0],2)
            self.assertEqual(original.read_text(),"X = 1\n")
            self.assertEqual(extra_source.read_text(),"Y = 2\n")

    def test_patch_does_not_weaken_safety_settings_to_force_equal_outcomes(self):
        import inspect
        src=inspect.getsource(patch.update_experiment)
        for dangerous in ('--omega-rate", "10000000"', '--ap-rate", "100000"',
                          '"--no-limit-cutter-w"', '"--hard-w-margin", "1.0"'):
            self.assertNotIn(dangerous, src)
        self.assertIn("resolve_mpc_config_argv",src)


class PairingContracts(unittest.TestCase):
    def test_exact_pairing_and_actual_seed_priority(self):
        r=wrap(1000)
        m=wrap(1000)
        # Outer seed is the policy seed, but scenario_seed is the physical reset.
        m["runs"][0]["seed"]=999
        d=compare.compare_scenarios(r,m)
        self.assertTrue(d["comparable"],d)

    def test_missing_initial_state_cannot_be_certified(self):
        r,m = wrap(1000),wrap(1000)
        del r["runs"][0]["reset_info"]["x_modal"]
        result=compare.compare_scenarios(r,m)
        self.assertFalse(result["comparable"])
        self.assertIn("initial_modal_state", result["unknown_metadata"])

    def test_mhe_bypass_is_exploratory_not_certified(self):
        for flag in ("undersampled_mhe_exploratory", "mhe_sampling_bypass_requested",
                     "restricted_speed_bypass_requested"):
            with self.subTest(flag=flag):
                r,m=wrap(1000),wrap(1000)
                m["metadata"]["mpc"][flag]=True
                result=compare.compare_scenarios(r,m)
                self.assertFalse(result["comparable"])
                self.assertIn("mpc." + flag,
                              {x["field"] for x in result["mismatches"]})

    def test_phase_sampling_cap_cannot_be_disabled_in_certified_comparison(self):
        r,m=wrap(1000),wrap(1000)
        m["metadata"]["mpc"]["omega_sampling_cap_enabled"]=False
        result=compare.compare_scenarios(r,m)
        self.assertFalse(result["comparable"])

    def test_fixed_finishing_ap_rejected(self):
        r,m=wrap(1000),wrap(1000,ap=.8)
        d=compare.compare_scenarios(r,m)
        self.assertFalse(d["comparable"])
        self.assertIn("ap_fixed_mm", {i["field"] for i in d["mismatches"]})

    def test_reset_modal_state_mismatch_rejected(self):
        r,m=wrap(1000),wrap(1000,initial=[0.01,.022])
        d=compare.compare_scenarios(r,m)
        self.assertIn("initial_modal_state", {i["field"] for i in d["mismatches"]})

    def test_restricted_mpc_range_rejected(self):
        r,m=wrap(1000),wrap(1000,cap=400.)
        d=compare.compare_scenarios(r,m)
        self.assertIn("mpc_effective_omega_max_rad_s", {i["field"] for i in d["mismatches"]})

    def test_force_metrics_required_for_certified_physical_comparison(self):
        obj=wrap(1000)
        del obj["runs"][0]["summary"]["peak_force_N"]
        with self.assertRaisesRegex(ValueError, "full-resolution"):
            compare._full_step_metrics(obj["runs"][0], obj["metadata"])

    def test_allow_mismatch_never_aggregates_unpaired_scenarios(self):
        with tempfile.TemporaryDirectory() as root:
            home=Path(root)
            for dirname in ("evaluation","mpc"):
                (home/dirname).mkdir()
            rl,mpc=wrap(1000),wrap(1000,ap=.75)
            for dirname,obj in (("evaluation",rl),("mpc",mpc)):
                (home/dirname/"trajectories_seed0.json").write_text(json.dumps([obj]))
            self.assertEqual(compare.main(["--run-dir",str(home),"--allow-mismatch"]),0)
            report=json.loads((home/"comparison/paired_comparison_report.json").read_text())
            self.assertEqual(report["status"],"EXPLORATORY_UNMATCHED")
            self.assertEqual(report["n_matched_mc"],0)
            self.assertFalse((home/"comparison/paired_scenario_summary.csv").exists())

    def test_missing_full_step_volume_never_reconstructed_from_decimation(self):
        obj=wrap(1000,full=False)
        with self.assertRaisesRegex(ValueError,"full-resolution"):
            compare._full_step_metrics(obj["runs"][0], obj["metadata"])

    def test_end_to_end_pairing_uses_all_mc_replicas(self):
        with tempfile.TemporaryDirectory() as root:
            home=Path(root)
            (home/"evaluation").mkdir()
            (home/"mpc").mkdir()
            rl,mpc=[],[]
            for ep in range(2):
                ep_rl={"episode":ep,"seed":0,"metadata":metadata(),"runs":[]}
                ep_mpc={"episode":ep,"seed":0,"metadata":metadata(),"runs":[]}
                ep_mpc["metadata"]["mpc"]={"effective_omega_max_rad_s":420.,
                    "limit_cutter_w":False,"hard_w_margin":1.0,"safety_guard_enabled":False,
                    "omega_rate_limit_rad_s2":1e7,"ap_rate_limit_mm_s":1e5,
                    "controller_dtheta_rad":0.1, "omega_sampling_cap_enabled":True,
                 "undersampled_mhe_exploratory":False,
                 "mhe_sampling_bypass_requested":False,
                 "restricted_speed_bypass_requested":False}
                for mc in range(3):
                    seed=1000+3*ep+mc
                    a,b=wrap(seed),wrap(seed)
                    a["runs"][0]["mc_index"]=mc
                    b["runs"][0]["mc_index"]=mc
                    ep_rl["runs"].append(a["runs"][0])
                    ep_mpc["runs"].append(b["runs"][0])
                rl.append(ep_rl);mpc.append(ep_mpc)
            (home/"evaluation"/"trajectories_seed0.json").write_text(json.dumps(rl))
            (home/"mpc"/"trajectories_seed0.json").write_text(json.dumps(mpc))
            (home/"evaluation"/"evaluation_manifest.json").write_text(
                json.dumps({"training_seeds":[0],"n_episodes":2,"n_mc":3}))
            self.assertEqual(compare.main(["--run-dir",str(home)]),0)
            with (home/"comparison"/"paired_mc_replicas.csv").open(newline="") as fh:
                rows=list(csv.DictReader(fh))
            self.assertEqual(len(rows),6)
            with (home/"comparison"/"paired_scenario_summary.csv").open(newline="") as fh:
                summary=list(csv.DictReader(fh))
            self.assertEqual(len(summary),2)
            self.assertEqual([int(r["n_mc"]) for r in summary],[3,3])

    def test_as_designed_study_keeps_method_specific_constraints_and_labels_them(self):
        with tempfile.TemporaryDirectory() as root:
            home=Path(root)
            for dirname in ("evaluation", "mpc"):
                (home/dirname).mkdir()
            rl,mpc=wrap(1000),wrap(1000)
            mpc["metadata"]["mpc"].update(
                omega_rate_limit_rad_s2=20000.0,
                ap_rate_limit_mm_s=20.0,
                limit_cutter_w=True,
                hard_w_margin=0.8,
            )
            (home/"evaluation/trajectories_seed0.json").write_text(json.dumps([rl]))
            (home/"mpc/trajectories_seed0.json").write_text(json.dumps([mpc]))
            (home/"evaluation/evaluation_manifest.json").write_text(
                json.dumps({"training_seeds":[0],"n_episodes":1,"n_mc":1}))
            self.assertEqual(compare.main(["--run-dir",str(home)]),2)
            self.assertEqual(compare.main(["--run-dir",str(home),
                                            "--study-design","as-designed"]),0)
            report=json.loads((home/"comparison/paired_comparison_report.json").read_text())
            self.assertEqual(report["status"],"PHYSICALLY_PAIRED_AS_DESIGNED")
            self.assertEqual(report["n_as_designed_mc"],1)
            self.assertEqual(report["n_equal_authority_mc"],0)
            with (home/"comparison/paired_scenario_summary.csv").open(newline="") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))),1)

    def test_noncontiguous_mc_or_scenario_indices_are_rejected(self):
        bad=wrap(1000)
        bad["runs"][0]["mc_index"]=3
        with self.assertRaisesRegex(ValueError,"noncontiguous MC"):
            compare._runs(bad)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            root.mkdir(exist_ok=True)
            bad["episode"]=2
            (root/"trajectories_seed0.json").write_text(json.dumps([bad]))
            with self.assertRaisesRegex(ValueError,"noncontiguous"):
                compare._episodes(root)

    def test_evaluation_manifest_rejects_missing_seed_or_replica(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ("evaluation","mpc"):
                (root/name).mkdir()
                (root/name/"trajectories_seed0.json").write_text(json.dumps([wrap(1000)]))
            (root/"evaluation/evaluation_manifest.json").write_text(
                json.dumps({"training_seeds":[0,1],"n_episodes":1,"n_mc":1}))
            with self.assertRaisesRegex(ValueError,"missing scenarios"):
                compare.main(["--run-dir",str(root)])

    def test_mc_pair_aggregation_does_not_pseudoreplicate(self):
        rows=[]
        for seed in [0]:
            for ep in [0,1]:
                for mc in range(5):
                    rows.append({"training_seed":seed,"episode":ep,"mc_index":mc,
                                 "rl_rms_w_m":2+mc,"mpc_rms_w_m":1+mc,
                                 "delta_mpc_minus_rl_rms_w_m":-1})
        outcomes=compare._summarize(rows)
        self.assertEqual(len(outcomes),2)
        self.assertEqual(outcomes[0]["n_mc"],5)
        self.assertEqual(outcomes[0]["delta_rms_w_m_mean"],-1)


class SpectrumContracts(unittest.TestCase):
    def test_welch_detects_known_sinusoid(self):
        fs=1000
        t=np.arange(8192)/fs
        f,p=spectrum.welch_displacement(np.sin(2*np.pi*83*t)*1e-3,fs,2048)
        self.assertAlmostEqual(float(f[np.argmax(p)]),83,delta=fs/2048)
        integrate = getattr(np, "trapezoid", np.trapz)
        self.assertAlmostEqual(float(integrate(p,f)), 0.5e-6,delta=0.05e-6)

    def test_stride_rejected(self):
        t=np.arange(256)*.001
        run={"times":t.tolist(),"w_sensor":[[.001]]*256,"length":256}
        with self.assertRaisesRegex(ValueError,"record_every"):
            spectrum._physical_trace(run,{"trajectory_record_every":4,"step_dt":.001},0)

if __name__=='__main__':
    unittest.main()
