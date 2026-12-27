"""Meta-reward cho Adaptive Reward Agent.

Đây KHÔNG phải phần thưởng robot nhận được từ ``TrajectoryTrackingReward``.
Mà là tín hiệu đánh giá hiệu suất điều khiển của robot trong một block N
episode, dùng làm reward để huấn luyện PPO cho Actor-Critic LSTM điều chỉnh
6 trọng số reward.

Reward này chỉ gồm 6 thành phần chi phí, mỗi thành phần là trung bình theo
timestep:
- Sai số bám quỹ đạo (vị trí, vận tốc, gia tốc) đã chuẩn hóa.
- Chi phí mô-men xoắn và độ mượt (biến thiên mô-men).
- Mức tiến gần giới hạn vận tốc.

Các thành phần được đo bằng ``AdaptiveRewardRunner`` từ đúng tín hiệu mà
``TrajectoryTrackingReward`` dùng: độ lớn mô-men trên ``tau`` đã áp dụng, còn
độ mượt trên ``tau_command_requested`` khi reward config bật
``smoothness_on_command``.
"""


# Trọng số của 6 thành phần chi phí (trung bình theo timestep) trong meta-objective.
META_WEIGHTS = {
    "position_error_sq": 1.0,
    "velocity_error_sq": 1.0,
    "acceleration_error_sq": 1.0,
    "torque_cost_sq": 1.0,
    "torque_smoothness_sq": 1.0,
    "velocity_margin_sq": 1.0,
}


def compute_adaptive_reward(metrics):
    """Tính reward cho Adaptive Reward Agent từ thống kê một block episode.

    Args:
        metrics: Dict gồm 6 khóa ``position_error_sq``,
            ``velocity_error_sq``, ``acceleration_error_sq``,
            ``torque_cost_sq``, ``torque_smoothness_sq``,
            ``velocity_margin_sq`` (đều là trung bình theo timestep).

    Returns:
        float: Reward càng cao khi robot bám tốt, mượt và ít mô-men.
    """
    values = {
        "position_error_sq": float(metrics.get("position_error_sq", 0.0)),
        "velocity_error_sq": float(metrics.get("velocity_error_sq", 0.0)),
        "acceleration_error_sq": float(
            metrics.get("acceleration_error_sq", 0.0)
        ),
        "torque_cost_sq": float(metrics.get("torque_cost_sq", 0.0)),
        "torque_smoothness_sq": float(
            metrics.get("torque_smoothness_sq", 0.0)
        ),
        "velocity_margin_sq": float(
            metrics.get("velocity_margin_sq", 0.0)
        ),
    }

    total_cost = sum(
        weight * values[key] for key, weight in META_WEIGHTS.items()
    )
    return float(-total_cost)
