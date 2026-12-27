"""Quỹ đạo hình sin tuần hoàn trong mặt phẳng Descartes."""

import numpy as np

from .base import CartesianTrajectoryBase


class CartesianSineTrajectory(CartesianTrajectoryBase):
    """Đường hình sin tuần hoàn theo phương ngang.

    Tham số hóa theo pha ``phi = omega * t``::

        x(t) = x_c + a_x * sin(phi)
        y(t) = y_c + a_y * sin(waves * phi)

    ``waves`` là số chu kỳ sin theo trục y trong một chu kỳ quỹ đạo (số nguyên
    dương). Quỹ đạo khép kín sau đúng một chu kỳ ``period``.
    """

    trajectory_type = "cartesian_sine"

    def __init__(
        self,
        a_x,
        a_y,
        waves,
        x_c,
        y_c,
        period,
        l1,
        l2,
        elbow="up",
    ):
        """Lưu biên độ, tần số không gian và tâm của quỹ đạo hình sin."""
        super().__init__(period=period, l1=l1, l2=l2, elbow=elbow)
        self.a_x = float(a_x)
        self.a_y = float(a_y)
        self.waves = float(waves)
        self.x_c = float(x_c)
        self.y_c = float(y_c)

        if self.a_x <= 0.0 or self.a_y <= 0.0:
            raise ValueError("Sine amplitudes must be positive.")
        if self.waves <= 0.0 or not np.isclose(self.waves, round(self.waves)):
            raise ValueError("Sine waves must be a positive integer.")

    def get_cartesian_reference(self, t):
        """Trả về vị trí/vận tốc/gia tốc Descartes trên đường hình sin."""
        phase = self.omega * float(t)

        # Vị trí Descartes.
        x = self.x_c + self.a_x * np.sin(phase)
        y = self.y_c + self.a_y * np.sin(self.waves * phase)
        # Vận tốc: đạo hàm bậc nhất theo thời gian.
        dx = self.a_x * self.omega * np.cos(phase)
        dy = (
            self.a_y
            * self.waves
            * self.omega
            * np.cos(self.waves * phase)
        )
        # Gia tốc: đạo hàm bậc hai theo thời gian.
        ddx = -self.a_x * self.omega ** 2 * np.sin(phase)
        ddy = (
            -self.a_y
            * (self.waves * self.omega) ** 2
            * np.sin(self.waves * phase)
        )
        return x, y, dx, dy, ddx, ddy

    def get_params(self):
        params = super().get_params()
        params.update(
            {
                "a_x": self.a_x,
                "a_y": self.a_y,
                "waves": self.waves,
                "x_c": self.x_c,
                "y_c": self.y_c,
            }
        )
        return params
