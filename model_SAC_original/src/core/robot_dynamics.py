"""Động lực học của robot phẳng hai khớp (2R)."""

import numpy as np

from src.config.robot_config import RobotPhysicsConfig


class RobotDynamics2R:
    """Tính các thành phần động lực học của robot 2R.

    Phương trình chuyển động:

        M(q) * ddq + C(q, dq) * dq + G(q) + F(dq) = tau

    Trong đó M là ma trận quán tính, C là ma trận Coriolis/ly tâm, G là trọng lực,
    F là ma sát nhớt và tau là mô men xoắn tác động lên hai khớp.
    """

    def __init__(self, parameters=None):
        """Khởi tạo động lực học từ một dict hoặc ``RobotPhysicsConfig``.

        Tham số:
            parameters: ``RobotPhysicsConfig``, ``dict`` tham số vật lý, hoặc ``None``
                để dùng bộ tham số danh định.
        """
        self.config = (
            parameters
            if isinstance(parameters, RobotPhysicsConfig)
            else RobotPhysicsConfig(**parameters)
            if parameters is not None
            else RobotPhysicsConfig()
        )
        # Dict tham số đã được kiểm tra và bổ sung các đại lượng dẫn xuất.
        self.parameters = self.config.build()

    def calculate_MCGF(self, q, dq):
        """Tính M, C, G, F tại vị trí ``q`` và vận tốc ``dq``.

        Trả về:
            tuple: ``(M, C, G, F)`` đều là mảng NumPy phục vụ giải phương trình động lực học.
        """
        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)
        if q.shape != (2,) or dq.shape != (2,):
            raise ValueError("q và dq phải có kích thước (2,).")
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(dq)):
            raise ValueError("q và dq phải chứa giá trị hữu hạn.")

        q1, q2 = q
        dq1, dq2 = dq
        p = self.parameters
        m1, m2, mm2 = p["m1"], p["m2"], p["mm2"]
        mL, l1, l2 = p["mL"], p["l1"], p["l2"]
        lc1, lc2 = p["lc1"], p["lc2"]
        I1, I2, IL = p["I1"], p["I2"], p["IL"]
        g, fv1, fv2 = p["g"], p["fv1"], p["fv2"]
        c2, s2 = np.cos(q2), np.sin(q2)

        # Ma trận quán tính đối xứng M.
        M11 = I1 + I2 + IL + m1 * lc1**2 + m2 * (
            l1**2 + lc2**2 + 2.0 * l1 * lc2 * c2
        ) + mm2 * l1**2
        M12 = I2 + IL + m2 * (lc2**2 + l1 * lc2 * c2)
        M22 = I2 + IL + m2 * lc2**2
        M = np.array([[M11, M12], [M12, M22]], dtype=np.float64)

        # Ma trận Coriolis/ly tâm C.
        h_c = m2 * l1 * lc2 + mL * l1 * l2
        C = np.array([
            [-h_c * dq2 * s2, -h_c * (dq1 + dq2) * s2],
            [h_c * dq1 * s2, 0.0],
        ], dtype=np.float64)

        # Véc tơ trọng lực G.
        G1 = g * (
            (m1 * lc1 + m2 * l1 + mm2 * l1 + mL * l1) * np.cos(q1)
            + (m2 * lc2 + mL * l2) * np.cos(q1 + q2)
        )
        G2 = g * (m2 * lc2 + mL * l2) * np.cos(q1 + q2)
        G = np.array([G1, G2], dtype=np.float64)

        # Ma sát nhớt tuyến tính theo vận tốc.
        F = np.array([fv1 * dq1, fv2 * dq2], dtype=np.float64)
        return M, C, G, F

    def calculate_acceleration(self, q, dq, tau):
        """Giải gia tốc góc ``ddq`` từ mô men xoắn đầu vào.

        Công thức: ``ddq = M^-1 * (tau - C @ dq - G - F)``.

        Trả về:
            tuple: ``(ddq, M, C, G, F)`` để vừa dùng cho mô phỏng vừa ghi log.
        """
        tau = np.asarray(tau, dtype=np.float64)
        if tau.shape != (2,) or not np.all(np.isfinite(tau)):
            raise ValueError("tau phải là mảng hữu hạn có kích thước (2,).")

        M, C, G, F = self.calculate_MCGF(q, dq)
        rhs = tau - C @ dq - G - F

        try:
            ddq = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("Ma trận quán tính của robot bị suy biến.") from exc

        if not np.all(np.isfinite(ddq)):
            raise RuntimeError("Gia tốc khớp không hữu hạn.")

        return ddq, M, C, G, F
