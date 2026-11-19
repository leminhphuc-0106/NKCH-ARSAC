"""Môi trường Gymnasium mô phỏng robot phẳng 2 khớp bám quỹ đạo."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.config.robot_config import (
    JointConfig,
    NoiseConfig,
    SimulationConfig,
    StateConfig,
)
from src.core.quintic_trajectory import QuinticTrajectory
from src.core.robot_dynamics import RobotDynamics2R
from src.core.trajectory_reward import TrajectoryTrackingReward


class Robot2REnv(gym.Env):
    """Môi trường RL cho robot 2R.

    Quan sát (12 chiều): ``q, dq, ddq, e_q, e_dq, e_ddq`` (mỗi đại lượng 2 khớp).
    Hành động (2 chiều): mô men xoắn chuẩn hóa trong ``[-1, 1]``, sau đó nhân với
    ``torque_limits`` để ra mô men vật lý.

    Tham số vật lý có thể được đặt trước mỗi episode qua ``set_parameter_set``,
    nhờ đó hỗ trợ domain randomization.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        parameter_set=None,
        pass_index=-1,
        excel_trial=-1,
        simulation_config=None,
        joint_config=None,
        state_config=None,
        noise_config=None,
    ):
        super().__init__()

        # 1. Cấu hình mô phỏng/khớp/trạng thái/nhiễu.
        self.sim_config = simulation_config or SimulationConfig()
        self.joint_config = joint_config or JointConfig()
        self.state_config = state_config or StateConfig()
        self.noise_config = noise_config or NoiseConfig()

        # 2. Bộ tham số robot (có thể được thay trước mỗi episode).
        self.parameter_set = None
        self.pass_index = int(pass_index)
        self.excel_trial = int(excel_trial)
        self.set_parameter_set(parameter_set, pass_index, excel_trial)

        # 3. Không gian hành động và quan sát.
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32
        )

        # 4. Hàm thưởng bám quỹ đạo.
        self.reward_function = TrajectoryTrackingReward(
            torque_limits=self.joint_config.torque_limits
        )

        # 5. Trạng thái khớp hiện tại.
        self.q = self.state_config.initial_q.copy()
        self.dq = self.state_config.initial_dq.copy()
        self.ddq = np.zeros(2, dtype=np.float64)

        # 6. Trạng thái tham chiếu (sẽ được cập nhật khi reset).
        self.q_ref = self.state_config.target_q.copy()
        self.dq_ref = np.zeros(2, dtype=np.float64)
        self.ddq_ref = np.zeros(2, dtype=np.float64)

        # 7. Trạng thái mô phỏng.
        self.time = 0.0
        self.step_count = 0
        self.trajectory = None
        self.last_tau = np.zeros(2, dtype=np.float64)

    def set_parameter_set(self, parameter_set, pass_index=-1, excel_trial=-1):
        """Cập nhật tham số vật lý trước khi bắt đầu một episode.

        Tham số:
            parameter_set: dict tham số vật lý, ``RobotPhysicsConfig`` hoặc ``None``
                (dùng bộ danh định).
            pass_index, excel_trial: định danh để ghi log/truy vết.
        """
        self.dynamics = RobotDynamics2R(parameters=parameter_set)
        self.parameter_set = self.dynamics.parameters
        self.pass_index = int(pass_index)
        self.excel_trial = int(excel_trial)

    def _get_observation(self):
        """Tạo véc tơ quan sát 12 chiều kèm nhiễu đo.

        Gồm trạng thái đo được và sai số so với quỹ đạo tham chiếu.
        """
        noise = self.noise_config
        q_m = self.q + self.np_random.normal(
            0.0, noise.position_noise_std, size=2
        )
        dq_m = self.dq + self.np_random.normal(
            0.0, noise.velocity_noise_std, size=2
        )
        ddq_m = self.ddq + self.np_random.normal(
            0.0, noise.acceleration_noise_std, size=2
        )

        observation = np.concatenate([
            q_m, dq_m, ddq_m,
            q_m - self.q_ref,
            dq_m - self.dq_ref,
            ddq_m - self.ddq_ref,
        ])
        return observation.astype(np.float32)

    def reset(self, *, seed=None, options=None):
        """Đưa robot về trạng thái đầu và tạo lại quỹ đạo tham chiếu.

        Chỉ nên gọi sau khi đã đặt tham số vật lý cho episode mới.
        """
        super().reset(seed=seed)

        self.q = self.state_config.initial_q.copy()
        self.dq = self.state_config.initial_dq.copy()
        self.ddq = np.zeros(2, dtype=np.float64)
        self.time = 0.0
        self.step_count = 0
        self.last_tau = np.zeros(2, dtype=np.float64)
        self.reward_function.reset()

        self.trajectory = QuinticTrajectory(
            q_start=self.state_config.initial_q,
            q_goal=self.state_config.target_q,
            duration=self.sim_config.episode_time,
        )
        self.q_ref, self.dq_ref, self.ddq_ref = self.trajectory.get_reference(0.0)

        return self._get_observation(), {
            "pass_index": self.pass_index,
            "excel_trial": self.excel_trial,
        }

    def step(self, action):
        """Thực hiện một bước mô phỏng.

        Thứ tự xử lý:
            1. Clip hành động vào ``[-1, 1]`` và đổi sang mô men vật lý.
            2. Giải động lực học để lấy gia tốc ``ddq``.
            3. Tích phân semi-implicit Euler để ra vận tốc/vị trí kế tiếp.
            4. Kiểm tra vi phạm giới hạn vị trí/vận tốc.
            5. Cập nhật thời gian, quỹ đạo tham chiếu, tính sai số và phần thưởng.
            6. Trả về ``(obs, reward, terminated, truncated, info)``.
        """
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
        tau = action * self.joint_config.torque_limits

        self.ddq, M, C, G, F = self.dynamics.calculate_acceleration(
            q=self.q, dq=self.dq, tau=tau
        )

        # Tích phân semi-implicit Euler.
        dt = self.sim_config.dt
        dq_next = self.dq + self.ddq * dt
        q_next = self.q + dq_next * dt

        # Kiểm tra vi phạm giới hạn trước khi cập nhật trạng thái.
        velocity_violation = bool(
            np.any(np.abs(dq_next) > self.joint_config.dq_limits)
        )
        position_violation = bool(
            np.any(q_next < self.joint_config.q_min)
            or np.any(q_next > self.joint_config.q_max)
        )

        self.dq, self.q = dq_next, q_next
        self.time += dt
        self.step_count += 1

        # Cập nhật quỹ đạo tham chiếu tại thời điểm mới.
        self.q_ref, self.dq_ref, self.ddq_ref = self.trajectory.get_reference(
            self.time
        )

        e_q = self.q - self.q_ref
        e_dq = self.dq - self.dq_ref
        e_ddq = self.ddq - self.ddq_ref
        terminated = bool(position_violation or velocity_violation)
        reward, reward_terms = self.reward_function.compute(
            e_q=e_q,
            e_dq=e_dq,
            e_ddq=e_ddq,
            tau=tau,
            out_of_bounds=terminated,
        )

        truncated = bool(
            self.step_count >= self.sim_config.max_steps and not terminated
        )
        observation = self._get_observation()

        info = {
            "time": float(self.time),
            "q": self.q.copy(),
            "dq": self.dq.copy(),
            "ddq": self.ddq.copy(),
            "q_ref": self.q_ref.copy(),
            "dq_ref": self.dq_ref.copy(),
            "ddq_ref": self.ddq_ref.copy(),
            "e_q": e_q.copy(),
            "e_dq": e_dq.copy(),
            "e_ddq": e_ddq.copy(),
            "tau": tau.copy(),
            "M": M.copy(),
            "C": C.copy(),
            "G": G.copy(),
            "F": F.copy(),
            "position_violation": position_violation,
            "velocity_violation": velocity_violation,
            "pass_index": self.pass_index,
            "excel_trial": self.excel_trial,
            **reward_terms,
        }

        self.last_tau = tau.copy()
        return observation, float(reward), terminated, truncated, info

    def close(self):
        """Không cần giải phóng tài nguyên vì môi trường không có renderer."""
        pass
