import sys
import unittest
from pathlib import Path

import numpy as np

# File nằm ở ``trainning/src/tests/`` nên parents[2] là ``trainning``.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config.env_config import (
    DQ_LIMITS,
    TORQUE_LIMITS,
    VELOCITY_SAFETY_FRACTION,
)
from src.environment import (
    Robot2REnv,
    RewardConfig,
    TrajectoryTrackingReward,
)


class RewardShapeTests(unittest.TestCase):
    """Kiểm tra hình dạng (shape) reward của cấu hình corrected_v2."""

    def test_corrected_v2_step_reward_is_non_negative(self):
        """Reward của bước sống phải >= 0 để không thưởng cho việc chết sớm."""
        env = Robot2REnv(reward_config=RewardConfig.corrected_v2())
        try:
            env.reset(seed=0)
            for _ in range(50):
                _, reward, terminated, truncated, _ = env.step(
                    env.action_space.sample()
                )
                if not terminated:
                    self.assertGreaterEqual(reward, 0.0)
                if terminated or truncated:
                    break
        finally:
            env.close()

    def test_corrected_v2_lower_cost_means_higher_reward(self):
        """Chi phí nhỏ hơn (sai số nhỏ hơn) phải cho reward cao hơn."""
        reward_fn = TrajectoryTrackingReward(RewardConfig.corrected_v2())

        good_reward, good_terms = reward_fn.compute(
            e_q=np.zeros(2),
            e_dq=np.zeros(2),
            e_ddq=np.zeros(2),
            tau=np.zeros(2),
            dq=np.zeros(2),
        )
        reward_fn.reset()
        bad_reward, bad_terms = reward_fn.compute(
            e_q=np.array([0.20, 0.20]),
            e_dq=np.array([0.30, 0.30]),
            e_ddq=np.zeros(2),
            tau=np.zeros(2),
            dq=np.zeros(2),
        )

        self.assertGreater(good_reward, bad_reward)
        self.assertGreaterEqual(bad_reward, 0.0)
        self.assertLess(good_terms["total_cost"], bad_terms["total_cost"])
        self.assertEqual(good_terms["capped_cost"], good_terms["total_cost"])


class SmoothnessSourceTests(unittest.TestCase):
    """Kiểm tra nguồn tín hiệu mô-men dùng cho chi phí độ mượt."""

    def test_corrected_v3_penalizes_requested_torque(self):
        """corrected_v3 phải đo độ mượt trên lệnh yêu cầu, không phải tau đã lọc."""
        cfg = RewardConfig.corrected_v3()
        reward_fn = TrajectoryTrackingReward(cfg)
        command = np.array([0.5 * TORQUE_LIMITS[0], 0.0])

        _, terms = reward_fn.compute(
            e_q=np.zeros(2),
            e_dq=np.zeros(2),
            e_ddq=np.zeros(2),
            tau=np.zeros(2),
            dq=np.zeros(2),
            tau_command=command,
        )

        expected = cfg.torque_smoothness_weight * np.sum(
            (command / TORQUE_LIMITS) ** 2
        )
        self.assertAlmostEqual(
            terms["torque_smoothness_cost"], expected, places=12
        )
        self.assertAlmostEqual(terms["torque_cost"], 0.0, places=12)

    def test_corrected_v2_keeps_applied_torque_smoothness(self):
        """corrected_v2 giữ nguyên hành vi cũ: độ mượt đo trên tau đã áp dụng."""
        cfg = RewardConfig.corrected_v2()
        reward_fn = TrajectoryTrackingReward(cfg)
        command = np.array([0.5 * TORQUE_LIMITS[0], 0.0])

        _, terms = reward_fn.compute(
            e_q=np.zeros(2),
            e_dq=np.zeros(2),
            e_ddq=np.zeros(2),
            tau=np.zeros(2),
            dq=np.zeros(2),
            tau_command=command,
        )

        self.assertAlmostEqual(terms["torque_smoothness_cost"], 0.0, places=12)

    def test_environment_passes_requested_torque_to_reward(self):
        """Môi trường phải truyền tau_command_requested vào hàm thưởng."""
        cfg = RewardConfig.corrected_v3()
        env = Robot2REnv(reward_config=cfg)
        try:
            env.reset(seed=0)
            action = np.array([0.5, -0.5], dtype=np.float32)
            _, _, _, _, info = env.step(action)
            expected = cfg.torque_smoothness_weight * np.sum(
                (info["tau_command_requested"] / TORQUE_LIMITS) ** 2
            )
            self.assertAlmostEqual(
                info["torque_smoothness_cost"], expected, places=12
            )
        finally:
            env.close()


class VelocitySafetyTests(unittest.TestCase):
    """Kiểm tra cơ chế chiếu an toàn vận tốc của môi trường."""

    def test_extreme_action_is_projected_before_velocity_violation(self):
        """Hành động cực đoan phải được chiếu để không vượt giới hạn vận tốc."""
        env = Robot2REnv(reward_config=RewardConfig.corrected_v1())
        try:
            env.reset(seed=42)
            _, _, _, _, info = env.step(np.ones(2, dtype=np.float32))

            self.assertTrue(info["velocity_safety_intervened"])
            self.assertTrue(info["velocity_safety_feasible"])
            self.assertFalse(info["velocity_violation"])
            np.testing.assert_array_less(
                np.abs(info["dq"]),
                DQ_LIMITS * VELOCITY_SAFETY_FRACTION + 1e-7,
            )
            np.testing.assert_array_less(
                np.abs(info["tau"]),
                TORQUE_LIMITS + 1e-7,
            )
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
