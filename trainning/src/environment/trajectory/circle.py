"""Quỹ đạo hình tròn trong mặt phẳng Descartes."""

import numpy as np

from .base import CartesianTrajectoryBase


class CartesianCircleTrajectory(CartesianTrajectoryBase):
    """Hình tròn tâm ``(x_c, y_c)`` bán kính ``radius``, chạy một vòng mỗi chu kỳ.

    Đầu cuối quay đều theo góc ``phi = omega * t`` nên vận tốc góc không đổi
    và quỹ đạo khép kín sau đúng một chu kỳ.
    """

    trajectory_type = "cartesian_circle"

    def __init__(self, radius, x_c, y_c, period, l1, l2, elbow="up"):
        """Lưu tâm và bán kính hình tròn."""
        super().__init__(period=period, l1=l1, l2=l2, elbow=elbow)
        self.radius = float(radius)
        self.x_c = float(x_c)
        self.y_c = float(y_c)

        if self.radius <= 0.0:
            raise ValueError("Circle radius must be positive.")

    def get_cartesian_reference(self, t):
        """Trả về vị trí/vận tốc/gia tốc Descartes trên hình tròn."""
        phase = self.omega * float(t)
        cos_phi = np.cos(phase)
        sin_phi = np.sin(phase)

        x = self.x_c + self.radius * cos_phi
        y = self.y_c + self.radius * sin_phi
        dx = -self.radius * self.omega * sin_phi
        dy = self.radius * self.omega * cos_phi
        ddx = -self.radius * self.omega ** 2 * cos_phi
        ddy = -self.radius * self.omega ** 2 * sin_phi
        return x, y, dx, dy, ddx, ddy

    def curvature(self, t):
        """Độ cong hình học không đổi ``1/radius``."""
        return 1.0 / self.radius

    def get_params(self):
        params = super().get_params()
        params.update(
            {"radius": self.radius, "x_c": self.x_c, "y_c": self.y_c}
        )
        return params
