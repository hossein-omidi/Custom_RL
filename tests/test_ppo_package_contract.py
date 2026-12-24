from __future__ import annotations
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ppo_reliability import reliability_checkpoint_rank, summarize_reliability_episodes


class ReliabilityRankingTests(unittest.TestCase):
    def test_completion_and_safety_outrank_volume_and_return(self):
        safe = dict(pass_completion_rate=0.8, safety_termination_rate=0.0, truncation_rate=0.0,
                    median_completed_volume_mm3=10.0, mean_max_displacement_m=0.001,
                    median_progress=1.0, mean_return=10.0)
        rich = dict(safe, median_completed_volume_mm3=1000.0, mean_return=1000.0)
        for worse in (dict(rich, pass_completion_rate=0.7), dict(rich, safety_termination_rate=0.2)):
            self.assertGreater(reliability_checkpoint_rank(safe), reliability_checkpoint_rank(worse))

    def test_roughing_ranks_volume_but_finishing_ranks_vibration(self):
        quiet = dict(pass_completion_rate=1.0, safety_termination_rate=0.0, truncation_rate=0.0,
                     median_completed_volume_mm3=10.0, mean_max_displacement_m=0.001,
                     median_progress=1.0, mean_return=10.0)
        deeper = dict(quiet, median_completed_volume_mm3=1000.0, mean_max_displacement_m=0.002)
        self.assertGreater(reliability_checkpoint_rank(deeper), reliability_checkpoint_rank(quiet))
        self.assertGreater(reliability_checkpoint_rank(quiet, finishing=True),
                           reliability_checkpoint_rank(deeper, finishing=True))

    def test_completed_return_only_uses_completed_episodes(self):
        rows = [
            {"return": 100.0, "pass_completed": True, "safety_termination": False, "truncated": False, "final_progress": 1.0, "max_displacement_m": 0.001, "productivity_reward_sum": 80.0},
            {"return": 9000.0, "pass_completed": False, "safety_termination": True, "truncated": False, "final_progress": 0.2, "max_displacement_m": 0.0031, "productivity_reward_sum": 7000.0},
            {"return": 200.0, "pass_completed": True, "safety_termination": False, "truncated": False, "final_progress": 1.0, "max_displacement_m": 0.0015, "productivity_reward_sum": 100.0},
        ]
        m = summarize_reliability_episodes(rows)
        self.assertAlmostEqual(m["pass_completion_rate"], 2/3)
        self.assertAlmostEqual(m["safety_termination_rate"], 1/3)
        self.assertAlmostEqual(m["median_completed_return"], 150.0)
        self.assertAlmostEqual(m["median_completed_productivity"], 90.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
