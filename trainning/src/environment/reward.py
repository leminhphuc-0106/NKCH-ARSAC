"""Hàm thưởng bám quỹ đạo và các cấu hình reward cho robot 2R."""

import numpy as np

from src.config.env_config import (
    DQ_LIMITS,
    ERROR_SCALE_ACCELERATION,
    ERROR_SCALE_POSITION,
    ERROR_SCALE_VELOCITY,
    OUT_OF_BOUNDS_PENALTY,
    TORQUE_LIMITS,
    W_ACCELERATION,
    W_POSITION,
    W_TORQUE,
    W_TORQUE_SMOOTHNESS,
    W_VELOCITY,
)


class RewardConfig:
    """Tham số cấu hình hàm thưởng cho các phiên bản thí nghiệm.

    Mỗi trường mô tả cách chuẩn hóa sai số và trọng số phạt tương ứng:

    - ``*_scale``: mẫu số để chuẩn hóa sai số vị trí/vận tốc/gia tốc (phải > 0).
    - ``*_weight``: trọng số nhân với bình phương sai số đã chuẩn hóa.
    - ``velocity_margin_fraction``: ngưỡng cảnh báo sớm so với giới hạn vận tốc.
    - ``survival_bonus``/``terminal_penalty``/``reward_scale``: các hằng số điều
      chỉnh reward mỗi bước và phạt khi kết thúc episode.
    - ``cost_cap``: nếu có, chi phí mỗi bước bị chặn trên để reward không âm.
    - ``smoothness_on_command``: nếu ``True``, chi phí độ mượt được tính trên
      mô-men yêu cầu trước bộ lọc/chiếu an toàn thay vì mô-men đã áp dụng.

    Dùng các factory ``legacy``, ``corrected_v1``, ``corrected_v2``,
    ``corrected_v3`` để tạo các bộ cấu hình dựng sẵn.
    """

    def __init__(
        self,
        name,
        position_scale,
        velocity_scale,
        acceleration_scale,
        position_weight,
        velocity_weight,
        acceleration_weight,
        torque_weight,
        torque_smoothness_weight,
        velocity_margin_fraction,
        velocity_margin_weight,
        survival_bonus,
        terminal_penalty,
        reward_scale,
        cost_cap=None,
        smoothness_on_command=False,
    ):
        self.name = str(name)
        self.position_scale = np.asarray(position_scale, dtype=np.float64)
        self.velocity_scale = np.asarray(velocity_scale, dtype=np.float64)
        self.acceleration_scale = np.asarray(acceleration_scale, dtype=np.float64)
        self.position_weight = float(position_weight)
        self.velocity_weight = float(velocity_weight)
        self.acceleration_weight = float(acceleration_weight)
        self.torque_weight = float(torque_weight)
        self.torque_smoothness_weight = float(torque_smoothness_weight)
        self.velocity_margin_fraction = float(velocity_margin_fraction)
        self.velocity_margin_weight = float(velocity_margin_weight)
        self.survival_bonus = float(survival_bonus)
        self.terminal_penalty = float(terminal_penalty)
        self.reward_scale = float(reward_scale)
        self.cost_cap = None if cost_cap is None else float(cost_cap)
        if not isinstance(smoothness_on_command, bool):
            raise ValueError("smoothness_on_command must be a boolean.")
        self.smoothness_on_command = bool(smoothness_on_command)

        # Các scale dùng để chia nên phải dương; trọng số và hệ số phạt phải
        # không âm để hàm thưởng giữ đúng ý nghĩa "chi phí".
        for name, scale in (
            ("position_scale", self.position_scale),
            ("velocity_scale", self.velocity_scale),
            ("acceleration_scale", self.acceleration_scale),
        ):
            if np.any(scale <= 0.0):
                raise ValueError(f"{name} must be positive.")
        for name, weight in (
            ("position_weight", self.position_weight),
            ("velocity_weight", self.velocity_weight),
            ("acceleration_weight", self.acceleration_weight),
            ("torque_weight", self.torque_weight),
            ("torque_smoothness_weight", self.torque_smoothness_weight),
            ("velocity_margin_weight", self.velocity_margin_weight),
            ("survival_bonus", self.survival_bonus),
            ("terminal_penalty", self.terminal_penalty),
            ("reward_scale", self.reward_scale),
        ):
            if weight < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if not 0.0 < self.velocity_margin_fraction <= 1.0:
            raise ValueError(
                "velocity_margin_fraction must be in the interval (0, 1]."
            )

        # Nếu bật cost_cap thì phần thưởng mỗi bước phải không âm, để việc
        # sống tiếp luôn tốt hơn hoặc bằng việc kết thúc episode sớm.
        if self.cost_cap is not None:
            if self.cost_cap <= 0.0:
                raise ValueError("cost_cap must be positive.")
            if self.survival_bonus < self.cost_cap:
                raise ValueError(
                    "survival_bonus must be >= cost_cap so that the step "
                    "reward is non-negative."
                )

    @classmethod
    def legacy(cls):
        """Bộ tham số reward kiểu cũ (không có survival bonus/biên vận tốc).

        Giữ để tái lập đúng kết quả các thí nghiệm đã lưu trước đây.
        """
        return cls(
            name="legacy",
            position_scale=ERROR_SCALE_POSITION,
            velocity_scale=ERROR_SCALE_VELOCITY,
            acceleration_scale=ERROR_SCALE_ACCELERATION,
            position_weight=W_POSITION,
            velocity_weight=W_VELOCITY,
            acceleration_weight=W_ACCELERATION,
            torque_weight=W_TORQUE,
            torque_smoothness_weight=W_TORQUE_SMOOTHNESS,
            velocity_margin_fraction=1.0,
            velocity_margin_weight=0.0,
            survival_bonus=0.0,
            terminal_penalty=OUT_OF_BOUNDS_PENALTY,
            reward_scale=1.0,
        )

    @classmethod
    def corrected_v1(cls):
        """Bản sửa lỗi đầu tiên: thêm survival bonus và phạt biên vận tốc.

        Lưu ý: nếu tổng chi phí vượt ``survival_bonus`` thì reward mỗi bước có
        thể âm, khiến policy có động lực kết thúc episode sớm; ``corrected_v2``
        khắc phục điểm này.
        """
        return cls(
            name="corrected_v1",  # Tên phiên bản cấu hình reward

            # Hệ số chuẩn hóa sai số vị trí của các khớp
            position_scale=np.array([0.25, 0.25], dtype=np.float64),

            # Hệ số chuẩn hóa vận tốc, lấy giới hạn vận tốc từ DQ_LIMITS
            velocity_scale=DQ_LIMITS.copy(),

            # Hệ số chuẩn hóa gia tốc cho từng khớp
            acceleration_scale=np.array([200.0, 400.0], dtype=np.float64),

            # Trọng số đánh giá sai số vị trí
            position_weight=3.5,

            # Trọng số đánh giá sai số vận tốc
            velocity_weight=4.0,

            # Trọng số đánh giá sai số gia tốc
            acceleration_weight=0.1,

            # Trọng số phạt khi mô-men xoắn sử dụng quá lớn
            torque_weight=0.001,

            # Trọng số phạt sự thay đổi mô-men xoắn giữa các bước liên tiếp
            torque_smoothness_weight=0.05,

            # Tỷ lệ biên an toàn so với giới hạn vận tốc cho phép
            velocity_margin_fraction=0.6,

            # Trọng số phạt khi vận tốc tiến gần đến giới hạn an toàn
            velocity_margin_weight=12.0,

            # Phần thưởng cộng thêm khi duy trì trạng thái hoạt động an toàn
            survival_bonus=0.2,

            # Mức phạt lớn khi hệ thống rơi vào trạng thái kết thúc không mong muốn
            terminal_penalty=100.0,

            # Hệ số điều chỉnh quy mô reward tổng thể
            reward_scale=0.1,
        )

    @classmethod
    def corrected_v2(cls):
        """Bản sửa lỗi "chết sớm để né chi phí" của corrected_v1.

        Tổng chi phí mỗi bước bị chặn trên bởi ``cost_cap`` và
        ``survival_bonus`` được đặt bằng ``cost_cap``. Nhờ đó reward mỗi bước
        (chưa kể phạt kết thúc) luôn nằm trong ``[0, reward_scale * cost_cap]``
        và không bao giờ âm. Vì reward của các bước sống luôn không âm, kết thúc
        episode sớm chỉ làm mất phần thưởng tương lai và phải chịu thêm
        ``terminal_penalty``, nên policy không còn động lực tự ngắt episode.
        """
        return cls(
            name="corrected_v2",
            position_scale=np.array([0.25, 0.25], dtype=np.float64),
            velocity_scale=DQ_LIMITS.copy(),
            acceleration_scale=np.array([200.0, 400.0], dtype=np.float64),
            position_weight=3.5,
            velocity_weight=4.0,
            acceleration_weight=0.1,
            torque_weight=0.001,
            torque_smoothness_weight=0.05,
            velocity_margin_fraction=0.6,
            velocity_margin_weight=12.0,
            survival_bonus=10.0,
            terminal_penalty=100.0,
            reward_scale=0.1,
            cost_cap=10.0,
        )

    @classmethod
    def corrected_v3(cls):
        """Bản sửa tiếp theo: đo độ mượt trên lệnh mô-men yêu cầu.

        Bộ lọc thông thấp ``TORQUE_FILTER_ALPHA`` và bước chiếu an toàn vận tốc
        làm biến thiên của ``tau`` áp dụng nhỏ hơn nhiều so với biến thiên của
        lệnh policy (``tau_command_requested``). Nếu vẫn tính
        ``torque_smoothness_cost`` trên ``tau`` áp dụng thì policy có thể giật
        lệnh mạnh mà vẫn được bộ lọc che, đồng thời chi phí còn phạt cả những
        lần bộ chiếu an toàn can thiệp ngoài ý muốn của policy.

        ``corrected_v3`` vì vậy tính độ mượt trên ``tau_command_requested``
        (trước lọc/chiếu), còn chi phí độ lớn mô-men vẫn tính trên ``tau`` đã
        áp dụng. Trọng số độ mượt được hạ từ 0.05 xuống 0.02 để bù việc tín
        hiệu lệnh gốc lớn hơn tín hiệu sau lọc (khoảng 16-18 lần trên policy
        đã huấn luyện của ``corrected_v2``).
        """
        return cls(
            name="corrected_v3",
            position_scale=np.array([0.25, 0.25], dtype=np.float64),
            velocity_scale=DQ_LIMITS.copy(),
            acceleration_scale=np.array([200.0, 400.0], dtype=np.float64),
            position_weight=3.5,
            velocity_weight=4.0,
            acceleration_weight=0.1,
            torque_weight=0.001,
            torque_smoothness_weight=0.02,
            velocity_margin_fraction=0.6,
            velocity_margin_weight=12.0,
            survival_bonus=10.0,
            terminal_penalty=100.0,
            reward_scale=0.1,
            cost_cap=10.0,
            smoothness_on_command=True,
        )

    def as_dict(self):
        """Chuyển cấu hình reward thành dict để ghi ra JSON."""
        return {
            "name": self.name,
            "position_scale": self.position_scale.tolist(),
            "velocity_scale": self.velocity_scale.tolist(),
            "acceleration_scale": self.acceleration_scale.tolist(),
            "position_weight": self.position_weight,
            "velocity_weight": self.velocity_weight,
            "acceleration_weight": self.acceleration_weight,
            "torque_weight": self.torque_weight,
            "torque_smoothness_weight": self.torque_smoothness_weight,
            "velocity_margin_fraction": self.velocity_margin_fraction,
            "velocity_margin_weight": self.velocity_margin_weight,
            "survival_bonus": self.survival_bonus,
            "terminal_penalty": self.terminal_penalty,
            "reward_scale": self.reward_scale,
            "cost_cap": self.cost_cap,
            "smoothness_on_command": self.smoothness_on_command,
        }


class TrajectoryTrackingReward:
    """Hàm thưởng bám quỹ đạo dạng "phần thưởng = survival_bonus - tổng chi phí".

    Chi phí gồm các số hạng bình phương đã chuẩn hóa cho sai số vị trí, vận tốc,
    gia tốc, độ lớn mô-men, độ trơn mô-men và mức tiến gần giới hạn vận tốc.
    Hàm giữ trạng thái ``previous_tau`` của tín hiệu dùng cho chi phí thay đổi
    mô-men (``tau`` đã áp dụng hoặc ``tau_command`` tùy cấu hình) để tính giữa
    hai bước liên tiếp.
    """

    def __init__(self, config=None):
        self.config = config if config is not None else RewardConfig.legacy()
        # Giá trị của bước trước dùng cho chi phí "smoothness": mô-men đã áp
        # dụng (mặc định) hoặc mô-men yêu cầu (khi smoothness_on_command=True).
        self.previous_tau = np.zeros(2, dtype=np.float64)

    def reset(self):
        """Đặt lại mô-men trước đó về 0 (gọi khi bắt đầu episode)."""
        self.previous_tau[:] = 0.0

    def compute(self, e_q, e_dq, e_ddq, tau, dq=None, tau_command=None):
        """Tính reward và các thành phần chi phí cho một bước.

        Args:
            e_q, e_dq, e_ddq: sai số bám vị trí/vận tốc/gia tốc (rad hoặc rad/s²).
            tau: mô-men đã áp dụng (N·m), dùng cho chi phí độ lớn mô-men.
            dq: vận tốc khớp hiện tại; nếu ``None`` thì bỏ qua chi phí biên vận tốc.
            tau_command: mô-men yêu cầu trước bộ lọc/chiếu an toàn. Nếu cấu
                hình bật ``smoothness_on_command`` và giá trị này được truyền
                thì chi phí độ mượt tính trên ``tau_command``; nếu không, tính
                trên ``tau`` như cũ.

        Returns:
            tuple: ``(reward, reward_terms)`` trong đó ``reward_terms`` là dict
            chứa từng thành phần chi phí và tổng để tiện log.
        """
        cfg = self.config

        # (1) Chi phí sai số vị trí: bình phương sai số đã chia thang vị trí.
        normalized_e_q = e_q / cfg.position_scale
        position_cost = cfg.position_weight * np.sum(normalized_e_q ** 2)

        # (2) Chi phí sai số vận tốc, chuẩn hóa theo giới hạn vận tốc.
        normalized_e_dq = e_dq / cfg.velocity_scale
        velocity_cost = cfg.velocity_weight * np.sum(normalized_e_dq ** 2)

        # (3) Chi phí sai số gia tốc, chuẩn hóa theo thang gia tốc.
        normalized_e_ddq = e_ddq / cfg.acceleration_scale
        acceleration_cost = cfg.acceleration_weight * np.sum(normalized_e_ddq ** 2)

        # (4) Chi phí độ lớn mô-men, chuẩn hóa theo giới hạn mô-men.
        normalized_tau = tau / TORQUE_LIMITS
        torque_cost = cfg.torque_weight * np.sum(normalized_tau ** 2)

        # (5) Chi phí thay đổi mô-men giữa hai bước liên tiếp (khuyến khích mượt).
        # Với smoothness_on_command, đo trên lệnh policy để bộ lọc/chiếu an
        # toàn không che mất rung lệnh và không phạt oan lần can thiệp an toàn.
        smoothness_tau = (
            tau_command
            if cfg.smoothness_on_command and tau_command is not None
            else tau
        )
        smoothness_tau = np.asarray(smoothness_tau, dtype=np.float64)
        delta_tau = smoothness_tau - self.previous_tau
        normalized_delta_tau = delta_tau / TORQUE_LIMITS
        torque_smoothness_cost = (
            cfg.torque_smoothness_weight * np.sum(normalized_delta_tau ** 2)
        )

        # (6) Chi phí biên vận tốc: chỉ phạt phần vượt ngưỡng an toàn.
        if dq is None:
            velocity_margin_cost = 0.0
        else:
            normalized_velocity = np.abs(dq) / DQ_LIMITS
            velocity_margin = np.maximum(
                normalized_velocity - cfg.velocity_margin_fraction, 0.0
            )
            velocity_margin_cost = (
                cfg.velocity_margin_weight * np.sum(velocity_margin ** 2)
            )

        self.previous_tau = smoothness_tau.copy()
        # Tổng chi phí của bước hiện tại (trước khi chặn trên).
        total_cost = float(
            position_cost
            + velocity_cost
            + acceleration_cost
            + torque_cost
            + torque_smoothness_cost
            + velocity_margin_cost
        )

        # Chặn chi phí dùng để tính thưởng. Với corrected_v2/corrected_v3,
        # survival_bonus == cost_cap nên reward mỗi bước luôn >= 0.
        capped_cost = (
            total_cost
            if cfg.cost_cap is None
            else min(total_cost, cfg.cost_cap)
        )
        # Reward cuối cùng: thưởng sống sót trừ chi phí, nhân hệ số quy mô.
        reward = cfg.reward_scale * (cfg.survival_bonus - capped_cost)

        reward_terms = {
            "position_cost": float(position_cost),
            "velocity_cost": float(velocity_cost),
            "acceleration_cost": float(acceleration_cost),
            "torque_cost": float(torque_cost),
            "torque_smoothness_cost": float(torque_smoothness_cost),
            "velocity_margin_cost": float(velocity_margin_cost),
            "survival_bonus": float(cfg.survival_bonus),
            "total_cost": float(total_cost),
            "capped_cost": float(capped_cost),
            "reward_scale": float(cfg.reward_scale),
        }
        return float(reward), reward_terms

    #Lấy trọng số reward hiện tại từ cấu hình
    def get_weights(self):
        """
        Lấy các trọng số reward hiện tại.

        Returns:
            np.ndarray: Mảng trọng số theo thứ tự:
            [
                position_weight,
                velocity_weight,
                acceleration_weight,
                torque_weight,
                torque_smoothness_weight,
                velocity_margin_weight
            ]
        """
        cfg = self.config

        return np.array([
            cfg.position_weight,
            cfg.velocity_weight,
            cfg.acceleration_weight,
            cfg.torque_weight,
            cfg.torque_smoothness_weight,
            cfg.velocity_margin_weight
        ], dtype=np.float64)

    #Cập nhật trọng số reward từ một mảng đầu vào
    def set_weights(self, weights):
        """
        Cập nhật trọng số reward từ một mảng đầu vào.

        Args:
            weights (array-like): Mảng gồm 6 trọng số theo thứ tự:
                [
                    position_weight,
                    velocity_weight,
                    acceleration_weight,
                    torque_weight,
                    torque_smoothness_weight,
                    velocity_margin_weight
                ]

        Raises:
            ValueError: Nếu số lượng trọng số không đúng hoặc có giá trị âm.
        """
        weights = np.asarray(weights, dtype=np.float64)

        if weights.shape != (6,):
            raise ValueError("weights must contain exactly 6 values.")

        if not np.all(np.isfinite(weights)):
            raise ValueError("All weights must be finite.")

        if np.any(weights < 0.0):
            raise ValueError("All weights must be non-negative.")

        (
            self.config.position_weight,
            self.config.velocity_weight,
            self.config.acceleration_weight,
            self.config.torque_weight,
            self.config.torque_smoothness_weight,
            self.config.velocity_margin_weight
        ) = weights.tolist()