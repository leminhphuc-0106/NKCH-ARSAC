"""Quỹ đạo tham chiếu bậc 5 (quintic) nối hai tư thế khớp."""

import numpy as np


class QuinticTrajectory:
    """Sinh quỹ đạo rest-to-rest bằng đa thức bậc 5 theo thời gian.

    Đa thức bậc 5 đảm bảo vận tốc và gia tốc bằng 0 ở cả hai đầu, giúp robot
    khởi động và dừng êm. Tại mỗi thời điểm ``t`` cung cấp bộ ba
    ``(q_ref, dq_ref, ddq_ref)`` cho bộ điều khiển bám quỹ đạo.
    """

    def __init__(self, q_start, q_goal, duration):
        """Lưu tư thế đầu/cuối và thời lượng quỹ đạo.

        Tham số:
            q_start: vị trí khớp ban đầu (mảng 2 phần tử).
            q_goal: vị trí khớp đích (mảng 2 phần tử).
            duration: thời gian đi hết quỹ đạo (giây), phải dương.
        """
        self.q_start = np.asarray(q_start, dtype=np.float64).copy()
        self.q_goal = np.asarray(q_goal, dtype=np.float64).copy()
        self.duration = float(duration)

        if self.duration <= 0.0:
            raise ValueError("Thời lượng quỹ đạo phải dương.")

        self.delta_q = self.q_goal - self.q_start

    def get_reference(self, t):
        """Trả về ``(q_ref, dq_ref, ddq_ref)`` tại thời điểm ``t``.

        - ``t <= 0``: giữ nguyên tư thế đầu, vận tốc/gia tốc bằng 0.
        - ``t >= T``: giữ nguyên tư thế đích, vận tốc/gia tốc bằng 0.
        - Ngược lại dùng đa thức ``s(r) = 10r^3 - 15r^4 + 6r^5`` với ``r = t/T``.
        """
        T = self.duration

        if t <= 0.0:
            return self.q_start.copy(), np.zeros(2), np.zeros(2)

        if t >= T:
            return self.q_goal.copy(), np.zeros(2), np.zeros(2)

        r = t / T
        r2, r3, r4, r5 = r**2, r**3, r**4, r**5

        # Hàm vị trí chuẩn hóa và đạo hàm bậc 1, 2 theo thời gian.
        s = 10.0 * r3 - 15.0 * r4 + 6.0 * r5
        ds = (30.0 * r2 - 60.0 * r3 + 30.0 * r4) / T
        dds = (60.0 * r - 180.0 * r2 + 120.0 * r3) / (T**2)

        q_ref = self.q_start + self.delta_q * s
        dq_ref = self.delta_q * ds
        ddq_ref = self.delta_q * dds

        return q_ref, dq_ref, ddq_ref
