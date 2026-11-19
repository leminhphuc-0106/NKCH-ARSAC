"""Hàm thưởng cho bài toán bám quỹ đạo của robot 2R."""

import numpy as np

from src.config.robot_config import NormalizationConfig, RewardConfig


class TrajectoryTrackingReward:
    """Tính phần thưởng = âm của tổng các chi phí bám quỹ đạo.

    Các thành phần chi phí:
        - Sai số vị trí, vận tốc, gia tốc (đã chuẩn hóa).
        - Công suất mô men xoắn sử dụng.
        - Độ mượt của mô men giữa hai bước liên tiếp.
        - Hình phạt khi vi phạm giới hạn khớp (out-of-bounds).
    """

    def __init__(
        self,
        reward_config=None,
        normalization_config=None,
        torque_limits=None,
    ):
        self.reward_config = (
            reward_config if reward_config is not None else RewardConfig()
        )
        self.normalization_config = (
            normalization_config
            if normalization_config is not None
            else NormalizationConfig()
        )

        if torque_limits is None:
            raise ValueError("Chưa cung cấp giới hạn mô men xoắn!")

        self.torque_limits = np.asarray(torque_limits, dtype=np.float64)
        if (
            self.torque_limits.shape != (2,)
            or not np.isfinite(self.torque_limits).all()
            or np.any(self.torque_limits <= 0)
        ):
            raise ValueError(
                f"Giới hạn mô men xoắn không hợp lệ: {self.torque_limits}"
            )

        # Mô men xoắn của bước trước, dùng để tính độ mượt.
        self.previous_tau = np.zeros(2, dtype=np.float64)

    def reset(self):
        """Xóa ký ức mô men xoắn cũ; gọi ở đầu mỗi episode."""
        self.previous_tau[:] = 0.0

    def compute(self, e_q, e_dq, e_ddq, tau, out_of_bounds=False):
        """Tính phần thưởng và các thành phần chi phí tại một bước.

        Tham số:
            e_q, e_dq, e_ddq: sai số bám vị trí/vận tốc/gia tốc so với quỹ đạo.
            tau: mô men xoắn thực tế tác động ở bước hiện tại.
            out_of_bounds: True nếu episode bị dừng do vi phạm giới hạn khớp.

        Trả về:
            tuple: ``(reward, reward_terms)``, trong đó ``reward`` là số thực âm và
            ``reward_terms`` là dict chi tiết từng cost để ghi log/debug.
        """
        cfg, norm = self.reward_config, self.normalization_config

        # 1. Chi phí sai số vị trí.
        normalized_e_q = e_q / norm.error_scale_position
        position_cost = cfg.w_position * np.sum(normalized_e_q**2)

        # 2. Chi phí sai số vận tốc.
        normalized_e_dq = e_dq / norm.error_scale_velocity
        velocity_cost = cfg.w_velocity * np.sum(normalized_e_dq**2)

        # 3. Chi phí sai số gia tốc.
        normalized_e_ddq = e_ddq / norm.error_scale_acceleration
        acceleration_cost = cfg.w_acceleration * np.sum(normalized_e_ddq**2)

        # 4. Chi phí công suất mô men xoắn.
        normalized_tau = tau / self.torque_limits
        torque_cost = cfg.w_torque * np.sum(normalized_tau**2)

        # 5. Chi phí thay đổi mô men xoắn (độ mượt).
        delta_tau = tau - self.previous_tau
        normalized_delta_tau = delta_tau / self.torque_limits
        torque_smoothness_cost = (
            cfg.w_torque_smoothness * np.sum(normalized_delta_tau**2)
        )

        self.previous_tau = tau.copy()

        # 6. Hình phạt khi vượt giới hạn khớp.
        out_of_bounds_cost = (
            cfg.out_of_bounds_penalty if out_of_bounds else 0.0
        )

        # 7. Tổng chi phí và phần thưởng = -tổng chi phí.
        total_cost = (
            position_cost
            + velocity_cost
            + acceleration_cost
            + torque_cost
            + torque_smoothness_cost
            + out_of_bounds_cost
        )
        reward = -float(total_cost)

        reward_terms = {
            "position_cost": float(position_cost),
            "velocity_cost": float(velocity_cost),
            "acceleration_cost": float(acceleration_cost),
            "torque_cost": float(torque_cost),
            "torque_smoothness_cost": float(torque_smoothness_cost),
            "out_of_bounds_cost": float(out_of_bounds_cost),
            "total_cost": float(total_cost),
        }

        return reward, reward_terms
