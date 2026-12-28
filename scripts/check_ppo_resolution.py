"""Paired open-loop replay. Compare accepted-state statistics at 1 ms cadence."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from custom_rl import register_envs
from custom_rl.envs.registration import gym_make_plate
from experiment import _load_experiment_config, resolve_env_options


def replay(mode, substeps, steps, seed, line, rpm=None, depth=None):
    cfg = _load_experiment_config(Path(__file__).resolve().parents[1] / "configs" / f"{mode}.yaml")
    kwargs = resolve_env_options(cfg)
    env = gym_make_plate(cfg["env_id"], dt=.001 / substeps, n_substeps=substeps,
                         reward_id=cfg["reward_id"], max_episode_steps=steps,
                         dynamics_uncertainty_std=cfg["noise"]["dynamics_uncertainty_std"], **kwargs)
    rows = []
    try:
        p = env.unwrapped.plant
        depth = (1.0 if p.control_ap else p.ap_fixed) if depth is None else depth
        if not p.ap_min <= depth <= p.ap_max or not 0 <= line <= p.L2:
            raise ValueError("Depth or milling line outside the plant bounds")
        env.reset(seed=seed, options={"y0": line, "ap": depth})
        for i in range(steps):
            speed = 0.35 * np.sin(2 * np.pi * i / 80)
            if rpm is not None:
                speed = 2 * (rpm*np.pi/30 - p.omega_min) / (p.omega_max - p.omega_min) - 1
                if not abs(speed) <= 1 + 1e-12:
                    raise ValueError("RPM outside the plant bounds")
            action = [speed]
            if p.control_ap:
                action.append(2*(depth-p.ap_min)/(p.ap_max-p.ap_min)-1)
            _, reward, end, cap, info = env.step(np.array(action))
            rows.append([info["interval_sensor_mean_square"][0], info["max_displacement_m"],
                         reward, *info["w_sensor"]])
            if end or cap:
                break
        return np.array(rows), info["termination_reason"]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--line", type=float, default=0.2)
    parser.add_argument("--mode", choices=("roughing", "finishing"))
    parser.add_argument("--depth", type=float, help="Constant depth in mm")
    parser.add_argument("--rpm", type=float, help="Constant rpm instead of the speed sweep")
    args = parser.parse_args()
    register_envs()
    for mode in ([args.mode] if args.mode else ["roughing", "finishing"]):
        runs = []
        for n in (4, 10, 20, 40):
            rows, reason = replay(mode, n, args.steps, args.seed, args.line, args.rpm, args.depth)
            print(mode, 1000/n, "us", len(rows), reason, "RMS_m", np.sqrt(rows[:,0].mean()),
                  "peak_m", rows[:,1].max(), "return", rows[:,2].sum())
            runs.append(rows)
        k = min(map(len, runs))
        for n, rows in zip((4, 10, 20), runs):
            err = rows[:k,3:] - runs[-1][:k,3:]
            print(mode, 1000/n, "us vs 25 us, common steps", k, "sensor RMSE_m", np.sqrt(np.mean(err**2)))


if __name__ == "__main__":
    main()
