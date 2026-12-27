"""Quỹ đạo hình số tám (lemniscate) dịch chuyển theo trục y."""

import numpy as np

from .base import CartesianTrajectoryBase


class CartesianLemniscateTrajectory(CartesianTrajectoryBase):
    """Hình số tám: x=a*sin(phi), y=yc+b*sin(2*phi).

    Tham số hóa theo pha ``phi = omega * t`` với ``omega = 2*pi/period``.
    Cung cấp tham chiếu Descartes (vị trí/vận tốc/gia tốc) và tham chiếu khớp
    (q, dq, ddq) thông qua động học nghịch và Jacobian giải tích.
    """

    trajectory_type = "cartesian_lemniscate"

    def __init__(self, a, b, y_c, period, l1, l2, elbow="up"):
        """Lưu tham số hình học của hình số tám."""
        super().__init__(period=period, l1=l1, l2=l2, elbow=elbow)
        self.a = float(a)
        self.b = float(b)
        self.y_c = float(y_c)

        if self.a <= 0.0 or self.b <= 0.0:
            raise ValueError("Lemniscate amplitudes must be positive.")

    def get_cartesian_reference(self, t):
        """Trả về (x, y, dx, dy, ddx, ddy) của quỹ đạo tại thời điểm ``t``.

        Đạo hàm bậc nhất/bậc hai theo thời gian lấy giải tích từ phương trình
        hình số tám đã cho.
        """
        phase = self.omega * float(t)
        sin_phi = np.sin(phase)
        cos_phi = np.cos(phase)
        sin_2phi = np.sin(2.0 * phase)
        cos_2phi = np.cos(2.0 * phase)

        # Vị trí Descartes.
        x = self.a * sin_phi
        y = self.y_c + self.b * sin_2phi
        # Vận tốc: đạo hàm bậc nhất (nhân omega, hệ số 2 của sin(2phi)).
        dx = self.a * self.omega * cos_phi
        dy = 2.0 * self.b * self.omega * cos_2phi
        # Gia tốc: đạo hàm bậc hai (hệ số omega², hệ số 4 từ sin(2phi)).
        ddx = -self.a * self.omega ** 2 * sin_phi
        ddy = -4.0 * self.b * self.omega ** 2 * sin_2phi
        return x, y, dx, dy, ddx, ddy

    def get_params(self):
        params = super().get_params()
        params.update({"a": self.a, "b": self.b, "y_c": self.y_c})
        return params
