import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config.env_config import DT, MAX_STEPS, NOMINAL_PARAMETERS
from src.config.train_config import TrainingConfig
from src.environment import (
    Robot2REnv,
    RewardConfig,
    SUPPORTED_TRAJECTORY_TYPES,
    make_fixed_trajectory_spec,
    sample_trajectory_spec,
    validate_trajectory_spec,
)
from src.training.paths import create_run_paths


class TrajectoryTimingTests(unittest.TestCase):
    """Kiểm tra tính tương thích giữa T, DT và max_episode_steps."""

    def test_sampled_trajectories_are_compatible(self):
        rng = np.random.default_rng(123)
        l1 = NOMINAL_PARAMETERS["l1"]
        l2 = NOMINAL_PARAMETERS["l2"]
        for trajectory_type in SUPPORTED_TRAJECTORY_TYPES:
            spec = sample_trajectory_spec(
                rng, trajectory_type=trajectory_type, l1=l1, l2=l2
            )
            self.assertLessEqual(spec["steps"], MAX_STEPS)
            self.assertAlmostEqual(
                spec["duration"], spec["steps"] * DT, places=9
            )
            self.assertAlmostEqual(
                spec["period"] * spec["cycles"],
                spec["duration"],
                places=9,
            )
            ok, reason, _ = validate_trajectory_spec(spec, l1=l1, l2=l2)
            self.assertTrue(ok, reason)

    def test_fixed_spec_all_types_can_build_env(self):
        for trajectory_type in SUPPORTED_TRAJECTORY_TYPES:
            spec = make_fixed_trajectory_spec(
                trajectory_type,
                period=6.0,
                l1=NOMINAL_PARAMETERS["l1"],
                l2=NOMINAL_PARAMETERS["l2"],
            )
            env = Robot2REnv(
                reward_config=RewardConfig.corrected_v2(),
                trajectory_type=spec["trajectory_type"],
                trajectory_options=spec["options"],
                trajectory_period=spec["period"],
                max_episode_steps=spec["steps"],
            )
            try:
                _, info = env.reset(seed=0)
                self.assertEqual(info["trajectory_type"], trajectory_type)
                self.assertEqual(info["max_episode_steps"], spec["steps"])
            finally:
                env.close()


class AdaptiveModePathTests(unittest.TestCase):
    """Kiểm tra phân tách thư mục kết quả Adaptive/Non-Adaptive."""

    def test_run_paths_separate_modes(self):
        with TemporaryDirectory() as tmp:
            base = replace(
                TrainingConfig(),
                result_root=Path(tmp),
                train_episodes=1,
            )
            non_adaptive = create_run_paths(
                replace(base, adaptive_reward_enabled=False)
            )
            adaptive = create_run_paths(
                replace(base, adaptive_reward_enabled=True)
            )
            self.assertIn("non_adaptive", non_adaptive.run_dir.parts)
            self.assertIn("adaptive", adaptive.run_dir.parts)


if __name__ == "__main__":
    unittest.main()
