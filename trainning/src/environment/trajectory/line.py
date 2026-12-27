"""Quỹ đạo đoạn thẳng qua lại (back-and-forth) trong mặt phẳng Descartes."""

import numpy as np

from .base import CartesianTrajectoryBase


class CartesianStraightLineTrajectory(CartesianTrajectoryBase):
    """Đoạn thẳng nối ``(x0, y0)`` và ``(x1, y1)``, chạy qua lại mỗi chu kỳ.

    Tham số di chuyển dọc đoạn thẳng dùng profiled cosine::

        s(phi) = 0.5 * (1 - cos(phi)),  phi = omega * t

    nên ``s`` biến thiên mượt trong ``[0, 1]``, vận tốc bằng 0 tại hai đầu và
    quỹ đạo tuần hoàn, không giật khi chuyển chu kỳ.
    """

    trajectory_type = "cartesian_line"

    def __init__(self, x0, y0, x1, y1, period, l1, l2, elbow="up"):
        """Lưu hai đầu đoạn thẳng và vectơ chỉ phương."""
        super().__init__(period=period, l1=l1, l2=l2, elbow=elbow)
        self.start = np.array([float(x0), float(y0)], dtype=np.float64)
        self.end = np.array([float(x1), float(y1)], dtype=np.float64)
        self.delta = self.end - self.start

        if not np.any(np.abs(self.delta) > 1e-12):
            raise ValueError("Straight line endpoints must be distinct.")

    def get_cartesian_reference(self, t):
        """Trả về vị trí/vận tốc/gia tốc Descartes dọc đoạn thẳng."""
        phase = self.omega * float(t)
        cos_phi = np.cos(phase)
        sin_phi = np.sin(phase)

        # Hệ số profiled cosine và các đạo hàm theo thời gian.
        s = 0.5 - 0.5 * cos_phi
        ds = 0.5 * self.omega * sin_phi
        dds = 0.5 * self.omega ** 2 * cos_phi

        x = self.start[0] + s * self.delta[0]
        y = self.start[1] + s * self.delta[1]
        dx = ds * self.delta[0]
        dy = ds * self.delta[1]
        ddx = dds * self.delta[0]
        ddy = dds * self.delta[1]
        return x, y, dx, dy, ddx, ddy

    def get_params(self):
        params = super().get_params()
        params.update(
            {
                "start_x": float(self.start[0]),
                "start_y": float(self.start[1]),
                "end_x": float(self.end[0]),
                "end_y": float(self.end[1]),
            }
        )
        return params
