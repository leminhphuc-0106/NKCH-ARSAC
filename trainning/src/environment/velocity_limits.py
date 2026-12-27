"""Chiếu mô-men yêu cầu vào miền ràng buộc mô-men và an toàn vận tốc."""

import numpy as np

from src.config.env_config import (
    DT,
    DQ_LIMITS,
    VELOCITY_SAFETY_FRACTION,
)


def project_torque_to_velocity_limits(
    requested_tau,
    torque_low,
    torque_high,
    M,
    bias,
    dq,
):
    """Trả về mô-men gần ``requested_tau`` nhất thỏa giới hạn mô-men/vận tốc.

    Vận tốc bước kế tiếp xấp xỉ tuyến tính theo mô-men:

        dq_next = dq + DT * M^-1 * (tau - bias)

    nên các ràng buộc ``|dq_next| <= DQ_LIMITS * VELOCITY_SAFETY_FRACTION``
    và ``torque_low <= tau <= torque_high`` đều là bất đẳng thức tuyến tính
    theo ``tau``. Hàm chiếu lần lượt lên từng siêu phẳng và từng cặp giao
    tuyến, rồi chọn điểm khả thi gần yêu cầu nhất.
    """
    safe_velocity_limits = DQ_LIMITS * VELOCITY_SAFETY_FRACTION
    # Quan hệ tuyến tính dq_next = velocity_offset + velocity_gain * tau,
    # với velocity_gain = DT * M^-1 và velocity_offset = dq - DT * M^-1 * bias.
    velocity_gain = DT * np.linalg.solve(M, np.eye(2))
    velocity_offset = dq - DT * np.linalg.solve(M, bias)

    # Thu thập mọi bất đẳng thức tuyến tính dạng normals·tau <= bounds, gồm:
    # giới hạn mô-men (tau <= high, -tau <= -low) và giới hạn vận tốc bước kế.
    normals = []
    bounds = []
    for joint in range(2):
        axis = np.zeros(2, dtype=np.float64)
        axis[joint] = 1.0
        normals.extend((axis, -axis))
        bounds.extend((torque_high[joint], -torque_low[joint]))
        normals.extend((velocity_gain[joint], -velocity_gain[joint]))
        bounds.extend((
            safe_velocity_limits[joint] - velocity_offset[joint],
            safe_velocity_limits[joint] + velocity_offset[joint],
        ))

    normals = np.asarray(normals, dtype=np.float64)
    bounds = np.asarray(bounds, dtype=np.float64)

    def is_feasible(candidate):
        """Kiểm tra một điểm mô-men có thỏa mọi ràng buộc (sai số 1e-9) không."""
        return bool(np.all(normals @ candidate <= bounds + 1e-9))

    # Nếu mô-men yêu cầu đã khả thi thì giữ nguyên.
    if is_feasible(requested_tau):
        return requested_tau.copy()

    # Ứng viên 1: chiếu vuông góc lên từng siêu phẳng ràng buộc.
    candidates = []
    for normal, bound in zip(normals, bounds):
        norm_squared = float(normal @ normal)
        if norm_squared <= 1e-16:
            continue
        projected = requested_tau - (
            (normal @ requested_tau - bound) / norm_squared
        ) * normal
        if is_feasible(projected):
            candidates.append(projected)

    # Ứng viên 2: giao điểm của từng cặp siêu phẳng (nghiệm của hệ 2 phương trình).
    for first in range(len(normals)):
        for second in range(first + 1, len(normals)):
            matrix = normals[[first, second]]
            if abs(float(np.linalg.det(matrix))) <= 1e-12:
                continue
            intersection = np.linalg.solve(
                matrix, bounds[[first, second]]
            )
            if is_feasible(intersection):
                candidates.append(intersection)

    # Không có ứng viên nào khả thi → báo thất bại để nơi gọi tự xử lý.
    if not candidates:
        return None

    # Chọn ứng viên khả thi có khoảng cách bình phương nhỏ nhất tới yêu cầu.
    return min(
        candidates,
        key=lambda candidate: float(
            np.sum((candidate - requested_tau) ** 2)
        ),
    )
