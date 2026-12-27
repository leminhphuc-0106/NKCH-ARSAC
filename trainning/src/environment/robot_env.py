"""Môi trường Gymnasium cho robot phẳng 2R bám quỹ đạo lemniscate."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.config.env_config import (
    ACCELERATION_NOISE_STD,
    DT,
    DQ_LIMITS,
    MAX_STEPS,
    POSITION_NOISE_STD,
    Q_MAX,
    Q_MIN,
    TORQUE_FILTER_ALPHA,
    TORQUE_LIMITS,
    TRAJECTORY_PERIOD,
    VELOCITY_NOISE_STD,
    VELOCITY_SAFETY_FRACTION,
)
from src.environment.dynamics import RobotDynamics2R
from src.environment.parameters import build_robot_parameters
from src.environment.reward import RewardConfig, TrajectoryTrackingReward
from src.environment.trajectory import (
    build_trajectory_from_spec,
    make_fixed_trajectory_spec,
    make_trajectory_from_config,
    sample_trajectory_spec,
    summarize_trajectory_spec,
)
from src.environment.velocity_limits import project_torque_to_velocity_limits


class Robot2REnv(gym.Env):
    """Môi trường Gymnasium cho robot phẳng 2R bám quỹ đạo lemniscate.

    - **Hành động** (``action_space``): 2 chiều trong ``[-1, 1]``, biểu diễn
      mô-men chuẩn hóa của hai khớp (nhân với ``TORQUE_LIMITS`` để ra N·m).
    - **Quan sát** (``observation_space``): 14 chiều gồm q, dq, ddq đo được có
      nhiễu, sai số so với tham chiếu (e_q, e_dq, e_ddq) và mô-men đã áp dụng
      chuẩn hóa.
    - **Kết thúc**: ``terminated`` khi vi phạm giới hạn khớp hoặc vận tốc;
      ``truncated`` khi hết ``MAX_STEPS``.

    Mô-men yêu cầu được lọc thông thấp và có cơ chế chiếu an toàn vận tốc để
    tránh vượt giới hạn vận tốc ngay cả với hành động cực đoan.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        parameter_set=None,
        pass_index=-1,
        excel_trial=-1,
        reward_config=None,
        trajectory_type=None,
        trajectory_options=None,
        trajectory_period=None,
        max_episode_steps=None,
        randomize_trajectory=False,
    ):
        """Khởi tạo môi trường với bộ tham số vật lý và cấu hình reward.

        Nếu ``randomize_trajectory=True``, mỗi lần ``reset`` sẽ lấy mẫu ngẫu
        nhiên loại quỹ đạo, tham số hình học, chu kỳ T và số bước tương ứng
        (không vượt quá ``max_episode_steps``). Nếu truyền ``trajectory_type``
        thì môi trường dùng quỹ đạo cố định đó (dùng cho simulation).
        """
        super().__init__()
        self.parameter_set = None
        self.pass_index = int(pass_index)
        self.excel_trial = int(excel_trial)

        # Cấu hình quỹ đạo: giới hạn số bước tối đa và cờ random theo episode.
        self.randomize_trajectory = bool(randomize_trajectory)
        self.episode_step_limit = int(
            MAX_STEPS if max_episode_steps is None else max_episode_steps
        )
        if self.episode_step_limit <= 0:
            raise ValueError("max_episode_steps must be positive.")
        self.max_episode_steps = self.episode_step_limit
        self.trajectory_spec = None

        # Dựng động lực học robot từ bộ tham số vật lý (mặc định là danh định).
        self.set_parameter_set(
            parameter_set=parameter_set,
            pass_index=pass_index,
            excel_trial=excel_trial,
        )

        # Hành động: 2 mô-men chuẩn hóa; quan sát: 14 chiều như mô tả ở class.
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32
        )

        # Hàm thưởng: mặc định dùng cấu hình "legacy" để tái lập thí nghiệm cũ.
        self.reward_config = (
            reward_config if reward_config is not None else RewardConfig.legacy()
        )
        self.reward_function = TrajectoryTrackingReward(self.reward_config)

        # Trạng thái khớp hiện tại, tham chiếu hiện tại và các biến thời gian.
        self.q = np.zeros(2, dtype=np.float64)
        self.dq = np.zeros(2, dtype=np.float64)
        self.ddq = np.zeros(2, dtype=np.float64)
        self.q_ref = np.zeros(2, dtype=np.float64)
        self.dq_ref = np.zeros(2, dtype=np.float64)
        self.ddq_ref = np.zeros(2, dtype=np.float64)
        self.time = 0.0
        self.step_count = 0
        # Quỹ đạo cố định (nếu có) được dựng ngay để simulation/kiểm tra dùng
        # được ``env.trajectory`` trước khi gọi reset.
        if (
            not self.randomize_trajectory
            and trajectory_type is not None
        ):
            self.trajectory_spec = make_fixed_trajectory_spec(
                trajectory_type=trajectory_type,
                options=trajectory_options,
                period=(
                    TRAJECTORY_PERIOD
                    if trajectory_period is None
                    else trajectory_period
                ),
                dt=DT,
                max_episode_steps=self.episode_step_limit,
                l1=self.parameter_set["l1"],
                l2=self.parameter_set["l2"],
                elbow="up",
                validate=True,
            )
            self.max_episode_steps = int(self.trajectory_spec["steps"])
        self.trajectory = self._make_trajectory()
        self.last_tau = np.zeros(2, dtype=np.float64)

    def set_parameter_set(self, parameter_set, pass_index=-1, excel_trial=-1):
        """Nạp bộ tham số vật lý mới và dựng lại đối tượng động lực học."""
        self.parameter_set = build_robot_parameters(parameter_set)
        self.dynamics = RobotDynamics2R(self.parameter_set)
        self.pass_index = int(pass_index)
        self.excel_trial = int(excel_trial)

    def _make_trajectory(self):
        """Tạo quỹ đạo từ spec hiện tại hoặc cấu hình mặc định env_config."""
        if self.trajectory_spec is not None:
            return build_trajectory_from_spec(
                self.trajectory_spec,
                l1=self.parameter_set["l1"],
                l2=self.parameter_set["l2"],
                elbow="up",
            )
        return make_trajectory_from_config(
            l1=self.parameter_set["l1"],
            l2=self.parameter_set["l2"],
            period=TRAJECTORY_PERIOD,
            elbow="up",
        )

    def _select_episode_trajectory(self):
        """Chọn quỹ đạo cho episode hiện tại (cố định hoặc lấy mẫu ngẫu nhiên)."""
        if self.randomize_trajectory:
            # np_random là Generator của Gymnasium, đã được seed trong reset().
            self.trajectory_spec = sample_trajectory_spec(
                rng=self.np_random,
                trajectory_type=None,
                dt=DT,
                max_episode_steps=self.episode_step_limit,
                l1=self.parameter_set["l1"],
                l2=self.parameter_set["l2"],
                elbow="up",
            )
            self.max_episode_steps = int(self.trajectory_spec["steps"])
        elif self.trajectory_spec is not None:
            self.max_episode_steps = int(self.trajectory_spec["steps"])
        else:
            # Chế độ cũ: quỹ đạo cố định trong env_config, độ dài MAX_STEPS.
            self.max_episode_steps = self.episode_step_limit

    def _trajectory_info(self):
        """Mô tả quỹ đạo hiện tại để đưa vào ``info`` của reset/step."""
        if self.trajectory_spec is not None:
            spec = summarize_trajectory_spec(self.trajectory_spec)
        else:
            params = self.trajectory.get_params()
            spec = {
                "trajectory_type": params.get(
                    "trajectory_type", "cartesian_unknown"
                ),
                "period": float(params.get("period", TRAJECTORY_PERIOD)),
                "duration": float(self.max_episode_steps * DT),
                "steps": int(self.max_episode_steps),
                "cycles": 1,
                "dt": float(DT),
                "max_episode_steps": int(self.episode_step_limit),
            }
        return {
            "trajectory_type": spec["trajectory_type"],
            "trajectory_spec": spec,
            "trajectory_period": float(spec["period"]),
            "episode_duration": float(spec["duration"]),
            "max_episode_steps": int(self.max_episode_steps),
        }

    def _get_observation(self):
        """Ghép quan sát 14 chiều (thêm nhiễu cảm biến Gaussian vào phép đo)."""
        # Đo vị trí/vận tốc/gia tốc khớp với nhiễu Gaussian cấu hình sẵn.
        q_measured = self.q + self.np_random.normal(
            loc=0.0, scale=POSITION_NOISE_STD, size=2
        )
        dq_measured = self.dq + self.np_random.normal(
            loc=0.0, scale=VELOCITY_NOISE_STD, size=2
        )
        ddq_measured = self.ddq + self.np_random.normal(
            loc=0.0, scale=ACCELERATION_NOISE_STD, size=2
        )

        # Sai số bám tại thời điểm hiện tại.
        e_q = q_measured - self.q_ref
        e_dq = dq_measured - self.dq_ref
        e_ddq = ddq_measured - self.ddq_ref
        # Thứ tự ghép: [q, dq, ddq, e_q, e_dq, e_ddq, tau_chuẩn_hóa] = 14 chiều.
        observation = np.concatenate(
            [
                q_measured,
                dq_measured,
                ddq_measured,
                e_q,
                e_dq,
                e_ddq,
                self.last_tau / TORQUE_LIMITS,
            ]
        )
        return observation.astype(np.float32)

    def reset(self, *, seed=None, options=None):
        """Đưa robot về trạng thái ban đầu trùng với tham chiếu tại t=0."""
        super().reset(seed=seed)
        self.time = 0.0
        self.step_count = 0
        self.last_tau = np.zeros(2, dtype=np.float64)
        self.reward_function.reset()

        # Chọn quỹ đạo cho episode này (random hoặc cố định) rồi dựng lại.
        self._select_episode_trajectory()
        self.trajectory = self._make_trajectory()
        self.q_ref, self.dq_ref, self.ddq_ref = self.trajectory.get_reference(0.0)
        self.q = self.q_ref.copy()
        self.dq = self.dq_ref.copy()
        # Gia tốc ban đầu ứng với mô-men bằng 0.
        self.ddq = self.dynamics.calculate_acceleration(
            q=self.q,
            dq=self.dq,
            tau=np.zeros(2, dtype=np.float64),
        )[0].copy()

        observation = self._get_observation()
        info = {
            "pass_index": self.pass_index,
            "excel_trial": self.excel_trial,
            **self._trajectory_info(),
        }
        return observation, info

    """bộ lọc an toàn (Safety Filter) đứng chặn ngay trước khi lệnh lực được gửi xuống động cơ thật."""
    def _project_torque_to_velocity_limits(
        self,
        requested_tau,
        torque_low,
        torque_high,
        M,
        bias,
    ):
        """Chuyển tiếp tới hàm chiếu mô-men để giữ vận tốc trong giới hạn."""
        return project_torque_to_velocity_limits(
            requested_tau=requested_tau,
            torque_low=torque_low,
            torque_high=torque_high,
            M=M,
            bias=bias,
            dq=self.dq,
        )

    def step(self, action):
        """Áp dụng một hành động, tiến hóa hệ một bước và trả về kết quả Gym.

        Quy trình: chuẩn hóa hành động → lọc mô-men → tính gia tốc → (nếu cần)
        chiếu an toàn vận tốc → cập nhật trạng thái → tính reward và cờ kết thúc.
        """
        action = np.asarray(action, dtype=np.float64).reshape(2)
        action = np.clip(action, -1.0, 1.0)

        # Đổi hành động chuẩn hóa [-1, 1] thành mô-men yêu cầu (N·m).
        tau_command_requested = action * TORQUE_LIMITS

        # Bộ lọc thông thấp bậc nhất. last_tau là mô-men ĐÃ ÁP DỤNG trước đó.
        # Cách này giữ mô-men áp dụng trong giới hạn động cơ đã cấu hình vì
        # đây là tổ hợp lồi của hai giá trị nằm trong các giới hạn đó.
        tau = self.last_tau + TORQUE_FILTER_ALPHA * (
            tau_command_requested - self.last_tau
        )
        tau = np.clip(tau, -TORQUE_LIMITS, TORQUE_LIMITS)

        # Gia tốc khớp từ phương trình động lực học với mô-men đã lọc.
        ddq, M, C, G, F = self.dynamics.calculate_acceleration(
            q=self.q, dq=self.dq, tau=tau
        )
        # Ước lượng vận tốc bước kế tiếp bằng tích phân Euler.
        dq_next = self.dq + ddq * DT
        velocity_safety_intervened = False
        velocity_safety_feasible = True
        if np.any(np.abs(dq_next) > DQ_LIMITS * VELOCITY_SAFETY_FRACTION):
            # Vận tốc kế tiếp vượt ngưỡng an toàn → chiếu mô-men về miền khả thi.
            velocity_safety_intervened = True
            # bias gộp các mô-men không phụ thuộc tau trong phương trình động lực học.
            bias = C @ self.dq + G + F
            # Khoảng mô-men khả thi sau khi qua bộ lọc thông thấp.
            torque_low = self.last_tau + TORQUE_FILTER_ALPHA * (
                -TORQUE_LIMITS - self.last_tau
            )
            torque_high = self.last_tau + TORQUE_FILTER_ALPHA * (
                TORQUE_LIMITS - self.last_tau
            )
            safe_tau = self._project_torque_to_velocity_limits(
                requested_tau=tau,
                torque_low=torque_low,
                torque_high=torque_high,
                M=M,
                bias=bias,
            )
            if safe_tau is None:
                # Không có điểm chiếu khả thi → dùng mô-men phanh khẩn cấp.
                velocity_safety_feasible = False
                braking_ddq = -self.dq / DT
                safe_tau = np.clip(
                    M @ braking_ddq + bias,
                    torque_low,
                    torque_high,
                )

            # Đảo ngược bộ lọc để tìm lệnh mô-men gốc tương ứng với safe_tau.
            tau_command = self.last_tau + (
                safe_tau - self.last_tau
            ) / TORQUE_FILTER_ALPHA
            tau_command = np.clip(
                tau_command, -TORQUE_LIMITS, TORQUE_LIMITS
            )
            # Áp lại bộ lọc với lệnh đã chiếu và tính lại gia tốc.
            tau = self.last_tau + TORQUE_FILTER_ALPHA * (
                tau_command - self.last_tau
            )
            ddq, M, C, G, F = self.dynamics.calculate_acceleration(
                q=self.q, dq=self.dq, tau=tau
            )
            dq_next = self.dq + ddq * DT
        else:
            tau_command = tau_command_requested.copy()

        # Cập nhật trạng thái khớp và thời gian bằng tích phân Euler.
        self.ddq = ddq.copy()
        q_next = self.q + dq_next * DT

        # Cờ vi phạm giới hạn cứng (dùng để quyết định kết thúc episode).
        velocity_violation = bool(np.any(np.abs(dq_next) > DQ_LIMITS))
        position_violation = bool(np.any(q_next < Q_MIN) or np.any(q_next > Q_MAX))

        self.dq = dq_next
        self.q = q_next
        self.time += DT
        self.step_count += 1

        # Cập nhật tham chiếu tại thời điểm mới (cả khớp lẫn Descartes).
        self.q_ref, self.dq_ref, self.ddq_ref = self.trajectory.get_reference(
            self.time
        )
        x_ref, y_ref, dx_ref, dy_ref, ddx_ref, ddy_ref = (
            self.trajectory.get_cartesian_reference(self.time)
        )

        # Sai số bám thật (không nhiễu) dùng để tính reward.
        e_q = self.q - self.q_ref
        e_dq = self.dq - self.dq_ref
        e_ddq = self.ddq - self.ddq_ref

        # Truyền cả mô-men đã áp dụng (cho chi phí độ lớn) và lệnh yêu cầu
        # trước lọc/chiếu an toàn (cho chi phí độ mượt nếu reward config yêu
        # cầu), để policy không thể giấu rung lệnh sau bộ lọc.
        reward, reward_terms = self.reward_function.compute(
            e_q=e_q,
            e_dq=e_dq,
            e_ddq=e_ddq,
            tau=tau,
            dq=self.dq,
            tau_command=tau_command_requested,
        )

        # Kết thúc khi vi phạm giới hạn; cộng thêm hình phạt kết thúc.
        terminated = bool(position_violation or velocity_violation)
        if terminated:
            reward -= (
                self.reward_config.reward_scale
                * self.reward_config.terminal_penalty
            )

        # Cắt episode khi chạm số bước tối đa của quỹ đạo hiện tại.
        truncated = bool(
            self.step_count >= self.max_episode_steps and not terminated
        )
        observation = self._get_observation()

        # Gom toàn bộ trạng thái, tham chiếu và các thành phần reward vào info.
        info = {
            "time": float(self.time),
            "q": self.q.copy(),
            "dq": self.dq.copy(),
            "ddq": self.ddq.copy(),
            "q_ref": self.q_ref.copy(),
            "dq_ref": self.dq_ref.copy(),
            "ddq_ref": self.ddq_ref.copy(),
            "x_ref": float(x_ref),
            "y_ref": float(y_ref),
            "dx_ref": float(dx_ref),
            "dy_ref": float(dy_ref),
            "ddx_ref": float(ddx_ref),
            "ddy_ref": float(ddy_ref),
            "e_q": e_q.copy(),
            "e_dq": e_dq.copy(),
            "e_ddq": e_ddq.copy(),
            "tau_command_requested": tau_command_requested.copy(),
            "tau_command": tau_command.copy(),
            "tau": tau.copy(),
            "M": M.copy(),
            "C": C.copy(),
            "G": G.copy(),
            "F": F.copy(),
            "position_violation": position_violation,
            "velocity_violation": velocity_violation,
            "velocity_safety_intervened": velocity_safety_intervened,
            "velocity_safety_feasible": velocity_safety_feasible,
            "pass_index": self.pass_index,
            "excel_trial": self.excel_trial,
            **self._trajectory_info(),
            **reward_terms,
        }

        # Lưu mô-men đã áp dụng để bộ lọc/smoothness dùng ở bước kế tiếp.
        self.last_tau = tau.copy()
        return observation, float(reward), terminated, truncated, info

    def close(self):
        """Không cần giải phóng tài nguyên vì môi trường không có cửa sổ render."""
        pass
