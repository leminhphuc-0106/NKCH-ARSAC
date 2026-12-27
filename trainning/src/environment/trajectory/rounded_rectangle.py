"""Quỹ đạo hình chữ nhật bo góc trong mặt phẳng Descartes."""

import numpy as np

from .base import CartesianTrajectoryBase


class _ArcLengthPath:
    """Đường đi ghép từ đoạn thẳng và cung tròn, tham số hóa theo độ dài cung.

    Mỗi đoạn lưu độ dài và vị trí bắt đầu theo cung. Phương thức
    :meth:`evaluate` trả về vị trí, đạo hàm bậc nhất và bậc hai theo độ dài
    cung ``s``. Nhờ dùng chung tham số ``s``, tốc độ đầu cuối không đổi và
    chuyển tiếp giữa các đoạn được mượt về vị trí lẫn hướng tiếp tuyến.
    """

    def __init__(self):
        self._segments = []
        self._length = 0.0

    @property
    def total_length(self):
        return self._length

    def add_line(self, p0, p1):
        """Thêm đoạn thẳng từ ``p0`` tới ``p1``."""
        p0 = np.asarray(p0, dtype=np.float64)
        p1 = np.asarray(p1, dtype=np.float64)
        delta = p1 - p0
        length = float(np.hypot(delta[0], delta[1]))
        if length <= 0.0:
            return
        self._segments.append(("line", length, self._length, p0, delta / length))
        self._length += length

    def add_arc(self, center, radius, start_angle, sweep):
        """Thêm cung tròn tâm ``center``, bán kính ``radius``, quét ``sweep``."""
        radius = float(radius)
        sweep = float(sweep)
        length = abs(radius * sweep)
        if length <= 0.0:
            return
        center = np.asarray(center, dtype=np.float64)
        self._segments.append(
            ("arc", length, self._length, center, radius, float(start_angle), sweep)
        )
        self._length += length

    def evaluate(self, s):
        """Trả về (x, y, dx/ds, dy/ds, d²x/ds², d²y/ds²) tại cung ``s``."""
        if self._length <= 0.0:
            raise ValueError("Empty arc-length path.")
        s = float(s) % self._length

        last_index = len(self._segments) - 1
        for index, segment in enumerate(self._segments):
            s_end = segment[2] + segment[1]
            if s < s_end or index == last_index:
                u = s - segment[2]
                if segment[0] == "line":
                    _, _, _, p0, tangent = segment
                    point = p0 + tangent * u
                    return (
                        float(point[0]),
                        float(point[1]),
                        float(tangent[0]),
                        float(tangent[1]),
                        0.0,
                        0.0,
                    )

                _, length, _, center, radius, start_angle, sweep = segment
                angle = start_angle + (u / length) * sweep
                cos_a = np.cos(angle)
                sin_a = np.sin(angle)
                x = center[0] + radius * cos_a
                y = center[1] + radius * sin_a
                # dp/ds là tiếp tuyến đơn vị (dấu theo chiều quét).
                direction = 1.0 if sweep >= 0.0 else -1.0
                tx = direction * -sin_a
                ty = direction * cos_a
                # d²p/ds² hướng về tâm với độ lớn 1/radius.
                kx = -cos_a / radius
                ky = -sin_a / radius
                return float(x), float(y), float(tx), float(ty), float(kx), float(ky)

        raise RuntimeError("Arc-length path evaluation failed.")


class CartesianRoundedRectangleTrajectory(CartesianTrajectoryBase):
    """Hình chữ nhật bo góc, chạy một vòng kín mỗi chu kỳ.

    Hình được ghép từ bốn cạnh thẳng và bốn cung tròn ở góc. Đầu cuối chạy
    đều theo độ dài cung nên vận tốc có độ lớn không đổi trên suốt đường đi.
    """

    trajectory_type = "cartesian_rounded_rectangle"

    def __init__(
        self,
        half_width,
        half_height,
        corner_radius,
        x_c,
        y_c,
        period,
        l1,
        l2,
        elbow="up",
    ):
        """Dựng đường đi kín từ kích thước hình chữ nhật và bán kính bo góc."""
        super().__init__(period=period, l1=l1, l2=l2, elbow=elbow)
        self.half_width = float(half_width)
        self.half_height = float(half_height)
        self.corner_radius = float(corner_radius)
        self.x_c = float(x_c)
        self.y_c = float(y_c)

        if self.half_width <= 0.0 or self.half_height <= 0.0:
            raise ValueError("Rounded rectangle half sizes must be positive.")
        if not (0.0 < self.corner_radius <= min(self.half_width, self.half_height)):
            raise ValueError(
                "corner_radius must be in (0, min(half_width, half_height)]."
            )

        self._path = self._build_path()

    def _build_path(self):
        """Ghép 4 cạnh thẳng và 4 cung tròn theo thứ tự ngược chiều kim đồng hồ."""
        w, h, r = self.half_width, self.half_height, self.corner_radius
        xc, yc = self.x_c, self.y_c
        ex, ey = w - r, h - r

        path = _ArcLengthPath()
        # Bắt đầu ở giữa cạnh dưới, đi sang phải.
        path.add_line((xc, yc - h), (xc + ex, yc - h))
        path.add_arc((xc + ex, yc - ey), r, -0.5 * np.pi, 0.5 * np.pi)
        path.add_line((xc + w, yc - ey), (xc + w, yc + ey))
        path.add_arc((xc + ex, yc + ey), r, 0.0, 0.5 * np.pi)
        path.add_line((xc + ex, yc + h), (xc - ex, yc + h))
        path.add_arc((xc - ex, yc + ey), r, 0.5 * np.pi, 0.5 * np.pi)
        path.add_line((xc - w, yc + ey), (xc - w, yc - ey))
        path.add_arc((xc - ex, yc - ey), r, np.pi, 0.5 * np.pi)
        path.add_line((xc - ex, yc - h), (xc, yc - h))
        return path

    def get_cartesian_reference(self, t):
        """Trả về vị trí/vận tốc/gia tốc Descartes dọc hình chữ nhật bo góc."""
        # Tốc độ theo độ dài cung: s(t) = speed * t, khép kín mỗi chu kỳ.
        speed = self._path.total_length / self.period
        s = speed * float(t)
        x, y, tx, ty, kx, ky = self._path.evaluate(s)
        dx = tx * speed
        dy = ty * speed
        ddx = kx * speed ** 2
        ddy = ky * speed ** 2
        return x, y, dx, dy, ddx, ddy

    def get_params(self):
        params = super().get_params()
        params.update(
            {
                "half_width": self.half_width,
                "half_height": self.half_height,
                "corner_radius": self.corner_radius,
                "x_c": self.x_c,
                "y_c": self.y_c,
                "path_length": self._path.total_length,
            }
        )
        return params
