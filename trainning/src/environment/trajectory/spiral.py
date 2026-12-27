"""Quỹ đạo hình xoắn ốc Archimedes trong mặt phẳng Descartes."""

import numpy as np

from .base import CartesianTrajectoryBase


class CartesianSpiralTrajectory(CartesianTrajectoryBase):
    """Xoắn ốc Archimedes từ bán kính ``r0`` tới ``r1`` qua ``turns`` vòng.

    Tham số hóa::

        theta(t) = turns * omega * t
        r(theta) = r0 + (r1 - r0) * theta / theta_max,  theta_max = 2*pi*turns

    Mỗi chu kỳ đầu cuối quét từ bán kính trong ra bán kính ngoài; đây là quỹ
    đạo hở nên điểm đầu và điểm cuối khác nhau.
    """

    trajectory_type = "cartesian_spiral"

    def __init__(
        self, r0, r1, turns, x_c, y_c, period, l1, l2, elbow="up"
    ):
        """Lưu bán kính trong/ngoài, số vòng và tâm xoắn ốc."""
        super().__init__(period=period, l1=l1, l2=l2, elbow=elbow)
        self.r0 = float(r0)
        self.r1 = float(r1)
        self.turns = float(turns)
        self.x_c = float(x_c)
        self.y_c = float(y_c)

        if self.r0 < 0.0 or self.r1 <= self.r0:
            raise ValueError("Spiral radii require 0 <= r0 < r1.")
        if self.turns <= 0.0:
            raise ValueError("Spiral turns must be positive.")

        self.theta_max = 2.0 * np.pi * self.turns
        # Hệ số tăng bán kính theo góc: r = r0 + radial_rate * theta.
        self.radial_rate = (self.r1 - self.r0) / self.theta_max

    def get_cartesian_reference(self, t):
        """Trả về vị trí/vận tốc/gia tốc Descartes dọc xoắn ốc."""
        theta = self.turns * self.omega * float(t)
        theta_dot = self.turns * self.omega

        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        radius = self.r0 + self.radial_rate * theta
        k = self.radial_rate

        # Vị trí trong hệ Descartes (tâm xoắn ốc + tọa độ cực).
        x = self.x_c + radius * cos_t
        y = self.y_c + radius * sin_t

        # Đạo hàm theo theta rồi nhân theta_dot (và bình phương cho gia tốc).
        dx_dtheta = k * cos_t - radius * sin_t
        dy_dtheta = k * sin_t + radius * cos_t
        ddx_dtheta2 = -2.0 * k * sin_t - radius * cos_t
        ddy_dtheta2 = 2.0 * k * cos_t - radius * sin_t

        dx = dx_dtheta * theta_dot
        dy = dy_dtheta * theta_dot
        ddx = ddx_dtheta2 * theta_dot ** 2
        ddy = ddy_dtheta2 * theta_dot ** 2
        return x, y, dx, dy, ddx, ddy

    def get_params(self):
        params = super().get_params()
        params.update(
            {
                "r0": self.r0,
                "r1": self.r1,
                "turns": self.turns,
                "x_c": self.x_c,
                "y_c": self.y_c,
            }
        )
        return params
