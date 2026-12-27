"""Động lực học robot 2R có ma sát nhớt và lực cản khí động học bậc hai."""

import numpy as np

from src.environment.parameters import build_robot_parameters


class RobotDynamics2R:
    """Mô hình động lực học của robot phẳng 2 khớp quay (2R).

    Cung cấp hai phép tính chính:

    - ``calculate_MCGF``: dựng các ma trận/vectơ trong phương trình động lực
      học ``M(q)·ddq + C(q,dq)·dq + G(q) + F(dq) = tau``.
    - ``calculate_acceleration``: giải phương trình trên để tìm gia tốc khớp
      ``ddq`` từ mô-men ``tau``.

    Ma sát nhớt tuyến tính và lực cản khí động học bậc hai được gộp vào vectơ
    ``F``.
    """

    def __init__(self, parameters):
        # Chuẩn hóa và bổ sung các thông số vật lý (I1, I2, lc1, lc2, ...).
        self.p = build_robot_parameters(parameters)

    def calculate_MCGF(self, q, dq):
        """Tính bộ (M, C, G, F) tại trạng thái (q, dq).

        - ``M``: ma trận quán tính 2x2 phụ thuộc góc khớp.
        - ``C``: ma trận Coriolis/ly tâm (nhân thêm với ``dq`` mới ra mô-men).
        - ``G``: vectơ trọng lực (mô-men do trọng lượng từng khớp).
        - ``F``: vectơ ma sát nhớt + lực cản khí động học.

        Returns:
            tuple: ``(M, C, G, F)`` đều là mảng ``numpy`` kích thước phù hợp.
        """
        q1, q2 = float(q[0]), float(q[1])
        dq1, dq2 = float(dq[0]), float(dq[1])
        p = self.p

        m1, m2, mm2 = p["m1"], p["m2"], p["mm2"]
        mL = p["mL"]
        l1, l2 = p["l1"], p["l2"]
        lc1, lc2 = p["lc1"], p["lc2"]
        I1, I2, IL = p["I1"], p["I2"], p["IL"]
        g = p["g"]
        fv1, fv2 = p["fv1"], p["fv2"]
        rho, Cd1, Cd2 = p["rho"], p["Cd1"], p["Cd2"]

        c2, s2 = np.cos(q2), np.sin(q2)

        # Ma trận quán tính M(q).
        M11 = (
            I1 + I2 + IL
            + m1 * lc1 ** 2
            + m2 * (l1 ** 2 + lc2 ** 2 + 2.0 * l1 * lc2 * c2)
            + mm2 * l1 ** 2
        )
        M12 = I2 + IL + m2 * (lc2 ** 2 + l1 * lc2 * c2)
        M22 = I2 + IL + m2 * lc2 ** 2
        M = np.array([[M11, M12], [M12, M22]], dtype=np.float64)

        # Ma trận Coriolis và lực ly tâm C(q,dq).
        h_c = m2 * l1 * lc2 + mL * l1 * l2
        C11 = -h_c * dq2 * s2
        C12 = -h_c * (dq1 + dq2) * s2
        C21 = h_c * dq1 * s2
        C22 = 0.0
        C = np.array([[C11, C12], [C21, C22]], dtype=np.float64)

        # Véctơ trọng lực G(q).
        G1 = g * (
            (m1 * lc1 + m2 * l1 + mm2 * l1 + mL * l1) * np.cos(q1)
            + (m2 * lc2 + mL * l2) * np.cos(q1 + q2)
        )
        G2 = g * (m2 * lc2 + mL * l2) * np.cos(q1 + q2)
        G = np.array([G1, G2], dtype=np.float64)

        # Ma sát nhớt cộng lực cản khí động học bậc hai.
        A1 = l1 * 0.05
        A2 = l2 * 0.05
        air_drag_1 = (
            0.5 * rho * Cd1 * A1 * (l1 ** 3 / 3.0) * dq1 * abs(dq1)
        )
        air_drag_2 = (
            0.5 * rho * Cd2 * A2 * (l2 ** 3 / 3.0) * dq2 * abs(dq2)
        )
        F = np.array(
            [fv1 * dq1 + air_drag_1, fv2 * dq2 + air_drag_2],
            dtype=np.float64,
        )
        return M, C, G, F

    def calculate_acceleration(self, q, dq, tau):
        """Tính gia tốc khớp ``ddq`` từ trạng thái (q, dq) và mô-men ``tau``.

        Xuất phát từ ``M·ddq + C·dq + G + F = tau`` suy ra
        ``ddq = M^-1 · (tau - C·dq - G - F)``.

        Returns:
            tuple: ``(ddq, M, C, G, F)`` để tái sử dụng các ma trận đã tính.

        Raises:
            RuntimeError: nếu ma trận quán tính suy biến hoặc ``ddq`` không hữu hạn.
        """
        M, C, G, F = self.calculate_MCGF(q, dq)
        # Vế phải của phương trình động lực học: tổng mô-men trừ nội lực/ngoại lực.
        rhs = tau - C @ dq - G - F
        try:
            ddq = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("Ma trận quán tính của robot suy biến.") from exc
        if not np.all(np.isfinite(ddq)):
            raise RuntimeError("Gia tốc khớp không hữu hạn.")
        return ddq, M, C, G, F
