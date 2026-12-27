"""Quỹ đạo hình tam giác đều bo góc trong mặt phẳng Descartes."""

import numpy as np

from .base import CartesianTrajectoryBase
from .rounded_rectangle import _ArcLengthPath


class CartesianTriangleTrajectory(CartesianTrajectoryBase):
    """Tam giác đều bo góc, chạy một vòng kín mỗi chu kỳ.

    Tam giác có đáy nằm ngang, tâm tại ``(x_c, y_c)``. Ba cạnh thẳng được nối
    với nhau bằng ba cung tròn bán kính ``corner_radius`` tại các đỉnh. Đầu
    cuối chạy đều theo độ dài cung nên vận tốc có độ lớn không đổi trên suốt
    đường đi.
    """

    trajectory_type = "cartesian_triangle"

    def __init__(
        self,
        side_length,
        corner_radius,
        x_c,
        y_c,
        period,
        l1,
        l2,
        elbow="up",
    ):
        """Dựng đường đi kín từ độ dài cạnh, bán kính bo góc và tâm tam giác."""
        super().__init__(period=period, l1=l1, l2=l2, elbow=elbow)
        self.side_length = float(side_length)
        self.corner_radius = float(corner_radius)
        self.x_c = float(x_c)
        self.y_c = float(y_c)

        if self.side_length <= 0.0:
            raise ValueError("Triangle side_length must be positive.")
        # Bán kính đường tròn nội tiếp tam giác đều = cạnh / (2*sqrt(3)).
        self._inradius = self.side_length / (2.0 * np.sqrt(3.0))
        if not (0.0 < self.corner_radius <= self._inradius):
            raise ValueError(
                "corner_radius must be in (0, side_length / (2*sqrt(3))]."
            )

        self._path = self._build_path()

    def _build_path(self):
        """Ghép 3 cạnh thẳng và 3 cung tròn theo thứ tự ngược chiều kim đồng hồ."""
        side = self.side_length
        r = self.corner_radius
        xc, yc = self.x_c, self.y_c
        circumradius = side / np.sqrt(3.0)
        inradius = self._inradius

        # Tọa độ tương đối so với tâm tam giác, theo thứ tự CCW.
        a_rel = np.array([-0.5 * side, -inradius], dtype=np.float64)
        b_rel = np.array([0.5 * side, -inradius], dtype=np.float64)
        c_rel = np.array([0.0, circumradius], dtype=np.float64)
        center = np.array([xc, yc], dtype=np.float64)
        a, b, c = a_rel + center, b_rel + center, c_rel + center

        # Khoảng cách từ đỉnh tới tiếp điểm trên cạnh kề: r / tan(60°/2).
        tangent_offset = r * np.sqrt(3.0)
        # Tâm cung tròn nằm trên đường phân giác, cách đỉnh 2r về phía tâm.
        scale = 1.0 - 2.0 * r / circumradius

        def unit(v):
            return v / np.linalg.norm(v)

        t_ab = unit(b - a)
        t_bc = unit(c - b)
        t_ca = unit(a - c)

        arc_b_center = b_rel * scale + center
        arc_c_center = c_rel * scale + center
        arc_a_center = a_rel * scale + center

        path = _ArcLengthPath()
        # Bắt đầu ở giữa cạnh đáy, đi sang phải về phía đỉnh B.
        bottom_mid = np.array([xc, yc - inradius], dtype=np.float64)
        path.add_line(bottom_mid, b - tangent_offset * t_ab)
        path.add_arc(
            arc_b_center,
            r,
            np.arctan2(
                (b - tangent_offset * t_ab - arc_b_center)[1],
                (b - tangent_offset * t_ab - arc_b_center)[0],
            ),
            2.0 * np.pi / 3.0,
        )
        path.add_line(b + tangent_offset * t_bc, c - tangent_offset * t_bc)
        path.add_arc(
            arc_c_center,
            r,
            np.arctan2(
                (c - tangent_offset * t_bc - arc_c_center)[1],
                (c - tangent_offset * t_bc - arc_c_center)[0],
            ),
            2.0 * np.pi / 3.0,
        )
        path.add_line(c + tangent_offset * t_ca, a - tangent_offset * t_ca)
        path.add_arc(
            arc_a_center,
            r,
            np.arctan2(
                (a - tangent_offset * t_ca - arc_a_center)[1],
                (a - tangent_offset * t_ca - arc_a_center)[0],
            ),
            2.0 * np.pi / 3.0,
        )
        path.add_line(a + tangent_offset * t_ab, bottom_mid)
        return path

    def get_cartesian_reference(self, t):
        """Trả về vị trí/vận tốc/gia tốc Descartes dọc tam giác bo góc."""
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
                "side_length": self.side_length,
                "corner_radius": self.corner_radius,
                "x_c": self.x_c,
                "y_c": self.y_c,
                "path_length": self._path.total_length,
            }
        )
        return params
