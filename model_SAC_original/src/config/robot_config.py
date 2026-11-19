"""Cấu hình vật lý, mô phỏng, khớp, trạng thái, nhiễu và phần thưởng cho robot 2R.

Toàn bộ hằng số của bài toán được tập trung ở đây để dễ chỉnh sửa và tái sử dụng.
"""

from dataclasses import dataclass, field

import numpy as np

# Danh sách 10 tham số vật lý được random hóa (cũng là tên cột Value_<name> trong Excel).
DEFAULT_PARAMETER_NAMES = (
    "m1", "m2", "mm2", "R_motor2",
    "l1", "l2", "b1", "b2", "fv1", "fv2",
)


@dataclass
class RobotPhysicsConfig:
    """Tham số vật lý của robot phẳng 2 khớp.

    Giá trị mặc định tương ứng với bộ tham số danh định (nominal). Khi huấn luyện
    với domain randomization, các trường này sẽ được ghi đè bằng một bộ tham số
    lấy từ file Excel trước mỗi episode.
    """

    gravity: float = 9.81

    m1: float = 0.1362
    m2: float = 0.082
    mm2: float = 0.105

    R_motor2: float = 0.025 / 2.0

    l1: float = 0.20
    l2: float = 0.15
    b1: float = 0.04
    b2: float = 0.03
    fv1: float = 0.01
    fv2: float = 0.01

    @property
    def parameter_names(self):
        """Trả về tuple tên các tham số vật lý theo đúng thứ tự quy ước."""
        return DEFAULT_PARAMETER_NAMES

    def to_dict(self):
        """Chuyển các tham số vật lý hiện tại thành dict để tính toán/kiểm tra."""
        return {
            name: getattr(self, name)
            for name in self.parameter_names
        }

    def build(self):
        """Kiểm tra tính hợp lệ của tham số và tính các đại lượng dẫn xuất.

        - Các tham số khối lượng/kích thước phải hữu hạn và dương.
        - Hệ số ma sát nhớt ``fv1``, ``fv2`` được phép bằng 0 nhưng không âm.
        - Sau đó tính khối tâm, mô men quán tính... phục vụ phương trình động lực học.

        Trả về:
            dict: bản sao tham số kèm các khóa dẫn xuất như ``lc1``, ``I1``, ``Im2``...
        """
        p = self.to_dict()
        p["g"] = float(self.gravity)

        # Kiểm tra các tham số bắt buộc phải dương.
        positive_parameters = [
            *self.parameter_names[:-2],
            "g",
        ]
        for name in positive_parameters:
            value = float(p.get(name, p.get("g")))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"Tham số phải hữu hạn và dương: {name}={value}"
                )

        # Ma sát nhớt có thể bằng 0.
        for name in ("fv1", "fv2"):
            value = float(p[name])
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"Tham số phải hữu hạn và không âm: {name}={value}"
                )

        # ----------------------------------------------------
        # Các đại lượng dẫn xuất dùng cho động lực học.
        # ----------------------------------------------------
        p["mL"] = 0.0
        p["IL"] = 0.0
        p["lc1"] = p["l1"] / 2.0
        p["lc2"] = p["l2"] / 2.0
        p["I1"] = p["m1"] * (p["l1"]**2 + p["b1"]**2) / 12.0
        p["I2"] = p["m2"] * (p["l2"]**2 + p["b2"]**2) / 12.0
        p["Im2"] = 0.5 * p["mm2"] * p["R_motor2"]**2
        return p


@dataclass
class RewardConfig:
    """Trọng số của từng thành phần chi phí trong hàm thưởng."""

    w_position: float = 10.0
    w_velocity: float = 2.0
    w_acceleration: float = 0.5
    w_torque: float = 0.001
    w_torque_smoothness: float = 0.01
    out_of_bounds_penalty: float = 5.0

    @classmethod
    def build(
        cls,
        w_position=20.0,
        w_velocity=5.0,
        w_acceleration=0.5,
        w_torque=0.001,
        w_torque_smoothness=0.01,
        out_of_bounds_penalty=5.0,
    ):
        """Tạo cấu hình phần thưởng với giá trị được ép kiểu float."""
        return cls(
            w_position=float(w_position),
            w_velocity=float(w_velocity),
            w_acceleration=float(w_acceleration),
            w_torque=float(w_torque),
            w_torque_smoothness=float(w_torque_smoothness),
            out_of_bounds_penalty=float(out_of_bounds_penalty),
        )


@dataclass
class NormalizationConfig:
    """Thang chuẩn hóa sai số để đưa các cost về cùng bậc độ lớn."""

    error_scale_position: np.ndarray = field(
        default_factory=lambda: np.array([np.pi, np.pi], dtype=np.float64)
    )
    error_scale_velocity: np.ndarray = field(
        default_factory=lambda: np.array([3.6652, 13.4], dtype=np.float64)
    )
    error_scale_acceleration: np.ndarray = field(
        default_factory=lambda: np.array([20.0, 50.0], dtype=np.float64)
    )

    @classmethod
    def build(
        cls,
        error_scale_position=None,
        error_scale_velocity=None,
        error_scale_acceleration=None,
    ):
        """Tạo cấu hình chuẩn hóa; dùng giá trị mặc định khi không truyền vào."""
        return cls(
            error_scale_position=np.asarray(
                error_scale_position if error_scale_position is not None
                else [np.pi, np.pi],
                dtype=np.float64,
            ),
            error_scale_velocity=np.asarray(
                error_scale_velocity if error_scale_velocity is not None
                else [3.6652, 13.4],
                dtype=np.float64,
            ),
            error_scale_acceleration=np.asarray(
                error_scale_acceleration if error_scale_acceleration is not None
                else [20.0, 50.0],
                dtype=np.float64,
            ),
        )


@dataclass
class SimulationConfig:
    """Bước thời gian mô phỏng và thời lượng một episode."""

    dt: float = 0.3
    episode_time: float = 4.8

    @property
    def max_steps(self):
        """Tổng số bước tối đa của một episode = thời lượng / dt."""
        return int(round(self.episode_time / self.dt))

    def set_config(self, dt=None, episode_time=None):
        """Cập nhật ``dt`` và/hoặc ``episode_time`` kèm kiểm tra hợp lệ."""
        if dt is not None:
            self.dt = float(dt)
        if episode_time is not None:
            self.episode_time = float(episode_time)

        if self.dt <= 0:
            raise ValueError("dt phải lớn hơn 0.")
        if self.episode_time <= 0:
            raise ValueError("episode_time phải lớn hơn 0.")


@dataclass
class JointConfig:
    """Giới hạn vị trí, vận tốc và mô men xoắn của hai khớp."""

    q_min: np.ndarray = field(
        default_factory=lambda: np.array([0.0, -np.pi], dtype=np.float64)
    )
    q_max: np.ndarray = field(
        default_factory=lambda: np.array([np.pi, np.pi], dtype=np.float64)
    )
    dq_limits: np.ndarray = field(
        default_factory=lambda: np.array([3.6652, 13.4], dtype=np.float64)
    )
    torque_limits: np.ndarray = field(
        default_factory=lambda: np.array([0.7845, 0.0981], dtype=np.float64)
    )


@dataclass
class StateConfig:
    """Trạng thái đầu và vị trí đích của robot."""

    initial_q: np.ndarray = field(
        default_factory=lambda: np.array([0.0, np.pi], dtype=np.float64)
    )
    initial_dq: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0], dtype=np.float64)
    )
    target_q: np.ndarray = field(
        default_factory=lambda: np.array(
            [np.pi / 2.0, -np.pi / 2.0], dtype=np.float64
        )
    )


@dataclass
class NoiseConfig:
    """Độ lệch chuẩn nhiễu đo đạc thêm vào quan sát."""

    position_noise_std: float = 0.001
    velocity_noise_std: float = 0.001
    acceleration_noise_std: float = 0.0
