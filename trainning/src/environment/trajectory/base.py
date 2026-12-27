"""Cơ sở chung cho các quỹ đạo Descartes và động học nghịch giải tích 2R.

Mọi quỹ đạo con chỉ cần cài đặt :meth:`get_cartesian_reference` trả về
``(x, y, dx, dy, ddx, ddy)``. Lớp cơ sở lo phần chuyển đổi Descartes sang
tham chiếu khớp ``(q, dq, ddq)`` bằng động học nghịch và Jacobian giải tích.
"""

import numpy as np

from src.config.env_config import Q_MAX, Q_MIN


def inverse_kinematics_2r(x, y, l1, l2, elbow="up"):
    """Giải động học nghịch giải tích cho robot phẳng 2R.

    Từ vị trí đầu cuối Descartes (x, y) tính ra góc khớp (q1, q2). Dùng luật
    cosin để tìm ``q2`` rồi suy ra ``q1``.

    Args:
        x, y: tọa độ đầu cuối (m) trong hệ cơ sở.
        l1, l2: chiều dài hai khâu (m).
        elbow: ``"up"`` hoặc ``"down"`` chọn nhánh nghiệm (dấu của q2).

    Returns:
        np.ndarray: vectơ góc khớp ``[q1, q2]`` (rad).

    Raises:
        ValueError: nếu điểm (x, y) nằm ngoài vùng với tới của robot.
    """
    # r² = x² + y² và luật cosin cho góc khớp thứ hai.
    r_sq = float(x) ** 2 + float(y) ** 2
    c2 = (r_sq - l1 ** 2 - l2 ** 2) / (2.0 * l1 * l2)

    if c2 < -1.0 - 1e-9 or c2 > 1.0 + 1e-9:
        r = np.sqrt(r_sq)
        raise ValueError(
            "Unreachable Cartesian reference: "
            f"r={r:.9f} m is outside [{abs(l1 - l2):.9f}, {l1 + l2:.9f}] m."
        )

    c2 = float(np.clip(c2, -1.0, 1.0))
    sign = 1.0 if elbow == "up" else -1.0
    # q2 = ±arccos(c2); atan2 giúp xác định q1 chính xác mọi góc phần tư.
    q2 = sign * np.arccos(c2)
    q1 = np.arctan2(y, x) - np.arctan2(
        l2 * np.sin(q2), l1 + l2 * np.cos(q2)
    )
    return np.array([q1, q2], dtype=np.float64)


class CartesianTrajectoryBase:
    """Lớp cơ sở của mọi quỹ đạo Descartes cho robot 2R.

    Giữ tham số hình học chung (chu kỳ, chiều dài khâu, nhánh elbow) và cung
    cấp hai API thống nhất:

    - :meth:`get_cartesian_reference`: vị trí/vận tốc/gia tốc Descartes.
    - :meth:`get_reference`: tham chiếu khớp ``(q, dq, ddq)`` sau khi giải IK.

    Lớp con bắt buộc ghi đè :meth:`get_cartesian_reference`.
    """

    trajectory_type = "cartesian_base"

    def __init__(self, period, l1, l2, elbow="up"):
        """Lưu tham số chung và tính tần số góc ``omega = 2*pi/period``."""
        self.period = float(period)
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.elbow = str(elbow)

        if self.period <= 0.0:
            raise ValueError("Trajectory period must be positive.")
        if self.l1 <= 0.0 or self.l2 <= 0.0:
            raise ValueError("Link lengths must be positive.")
        self.omega = 2.0 * np.pi / self.period

    def get_cartesian_reference(self, t):
        """Trả về (x, y, dx, dy, ddx, ddy) tại thời điểm ``t`` (lớp con cài)."""
        raise NotImplementedError

    def get_reference(self, t):
        """Trả về tham chiếu khớp (q_ref, dq_ref, ddq_ref) tại thời điểm ``t``.

        Quy trình: lấy tham chiếu Descartes → giải IK ra q → kiểm tra giới hạn
        khớp → dùng Jacobian và đạo hàm Jacobian để suy ra dq và ddq.

        Raises:
            ValueError: khi tham chiếu vi phạm giới hạn khớp, gần điểm kỳ dị,
                hoặc cho giá trị không hữu hạn.
        """
        x, y, dx, dy, ddx, ddy = self.get_cartesian_reference(t)
        q_ref = inverse_kinematics_2r(
            x=x, y=y, l1=self.l1, l2=self.l2, elbow=self.elbow
        )

        # Bảo đảm tham chiếu không vượt giới hạn khớp vật lý.
        if np.any(q_ref < Q_MIN) or np.any(q_ref > Q_MAX):
            raise ValueError(
                "IK reference violates joint limits: "
                f"q_ref={q_ref}, Q_MIN={Q_MIN}, Q_MAX={Q_MAX}"
            )

        q1, q2 = float(q_ref[0]), float(q_ref[1])
        s1, c1 = np.sin(q1), np.cos(q1)
        s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)

        # Jacobian hình học J(q) ánh xạ vận tốc khớp sang vận tốc đầu cuối.
        J = np.array(
            [
                [-self.l1 * s1 - self.l2 * s12, -self.l2 * s12],
                [self.l1 * c1 + self.l2 * c12, self.l2 * c12],
            ],
            dtype=np.float64,
        )

        # det(J) = l1*l2*sin(q2); gần 0 nghĩa là gần điểm kỳ dị (duỗi/gập hết).
        determinant = self.l1 * self.l2 * np.sin(q2)
        if abs(determinant) < 1e-6:
            raise ValueError(
                "Near-singular Jacobian for Cartesian reference: "
                f"q_ref={q_ref}, det(J)={determinant}."
            )

        # Vận tốc khớp: dq = J^-1 * dp (dp là vận tốc đầu cuối Descartes).
        dp = np.array([dx, dy], dtype=np.float64)
        dq_ref = np.linalg.solve(J, dp)

        # Đạo hàm theo thời gian của Jacobian, dùng để tính gia tốc khớp.
        Jdot = np.array(
            [
                [
                    -self.l1 * c1 * dq_ref[0]
                    - self.l2 * c12 * (dq_ref[0] + dq_ref[1]),
                    -self.l2 * c12 * (dq_ref[0] + dq_ref[1]),
                ],
                [
                    -self.l1 * s1 * dq_ref[0]
                    - self.l2 * s12 * (dq_ref[0] + dq_ref[1]),
                    -self.l2 * s12 * (dq_ref[0] + dq_ref[1]),
                ],
            ],
            dtype=np.float64,
        )

        # Gia tốc khớp: ddq = J^-1 * (ddp - Jdot * dq).
        ddp = np.array([ddx, ddy], dtype=np.float64)
        ddq_ref = np.linalg.solve(J, ddp - Jdot @ dq_ref)

        if not (
            np.all(np.isfinite(q_ref))
            and np.all(np.isfinite(dq_ref))
            and np.all(np.isfinite(ddq_ref))
        ):
            raise ValueError(
                f"Non-finite {self.trajectory_type} reference."
            )

        return q_ref, dq_ref, ddq_ref

    def get_params(self):
        """Trả về mô tả ngắn của quỹ đạo (dùng để ghi log/cấu hình)."""
        return {
            "trajectory_type": self.trajectory_type,
            "period": self.period,
            "elbow": self.elbow,
        }
