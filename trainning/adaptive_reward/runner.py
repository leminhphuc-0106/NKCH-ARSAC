"""Runner điều phối Adaptive Reward Agent (chỉ PPO Actor-Critic LSTM).

Luồng xử lý:

    Robot chạy N episode
        |
        v
    observe_step() / end_episode() tích lũy thông tin episode
        |
        v
    Sau N episode: tổng hợp state 18 chiều
        [6 trọng số hiện tại, 6 đặc trưng khớp 1, 6 đặc trưng khớp 2]
        |
        v
    History Buffer (1 lần ra quyết định trước đó)
        mỗi timestep = [state 18 chiều, 6 hành động model đã xuất]
        |
        v
    Actor-Critic LSTM (PPO)  ---->  action (6)
        |
        v
    AdaptiveRewardWrapper cập nhật 6 trọng số reward theo bước nhân
        |
        v
    Reward mới được dùng cho N episode tiếp theo

Adaptive Reward Agent được huấn luyện bằng PPO với meta-reward tính từ hiệu
suất điều khiển robot (xem ``objective.py``), hoàn toàn tách biệt với reward
mà robot nhận từ ``TrajectoryTrackingReward``.
"""

from collections import deque
from pathlib import Path

import numpy as np
import torch

from src.config.env_config import DQ_LIMITS, TORQUE_LIMITS

from .model import ACTION_HIGH, ACTION_LOW, RecurrentActorCritic
from .objective import compute_adaptive_reward
from .ppo import AdaptivePPOTrainer, AdaptiveRewardPPOConfig
from .wrapper import AdaptiveRewardWrapper


SEVERITY_KEYS = (
    "position",
    "velocity",
    "acceleration",
    "torque",
    "torque_smoothness",
    "velocity_margin",
)


class AdaptiveRewardRunner:
    """Điều phối nhận dữ liệu, tổng hợp episode và cập nhật trọng số."""

    def __init__(
        self,
        reward_function,
        model_path=None,
        device=None,
        alpha=1.0,
        history_length=1,
        deterministic=False,
        hidden_dim=256,
        num_layers=2,
        ppo_config=None,
        episode_freq=5,
        checkpoint_path=None,
        seed=42,
    ):
        """
        Args:
            reward_function: Đối tượng ``TrajectoryTrackingReward``.
            model_path: Checkpoint Actor-Critic LSTM để khôi phục (nếu có).
            device: "cpu"/"cuda"; None sẽ tự chọn.
            alpha: Hệ số nhân cho log-step tối đa của hành động PPO.
            history_length: Số timestep gần nhất đưa vào LSTM (mặc định 1).
            deterministic: True dùng mean Gaussian, False lấy mẫu (PPO cần mẫu).
            hidden_dim, num_layers: Kiến trúc LSTM khi không truyền ppo_config.
            ppo_config: ``AdaptiveRewardPPOConfig`` cho PPO trainer.
            episode_freq: Số episode N giữa hai lần cập nhật trọng số.
            checkpoint_path: Nơi lưu checkpoint Actor-Critic LSTM.
            seed: Seed cho xáo trộn minibatch của PPO.
        """
        self.reward_function = reward_function
        self.episode_freq = max(1, int(episode_freq))
        self.history_length = max(1, int(history_length))
        self.deterministic = bool(deterministic)
        self.checkpoint_path = (
            None if checkpoint_path is None else Path(checkpoint_path)
        )

        # ---------------------------------
        # 1. Thiết lập thiết bị
        # ---------------------------------
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # ---------------------------------
        # 2. Cấu hình PPO và Actor-Critic LSTM
        # ---------------------------------
        if ppo_config is None:
            ppo_config = AdaptiveRewardPPOConfig(
                hidden_dim=hidden_dim,
                num_layers=num_layers,
            )

        self.model = RecurrentActorCritic(
            state_dim=24,
            action_dim=6,
            hidden_dim=ppo_config.hidden_dim,
            num_layers=ppo_config.num_layers,
        )
        self.model.to(self.device)
        self.model.eval()

        self.trainer = AdaptivePPOTrainer(
            model=self.model,
            config=ppo_config,
            device=self.device,
            seed=seed,
        )

        # ---------------------------------
        # 3. Khôi phục checkpoint nếu có
        # ---------------------------------
        if model_path is not None:
            model_path = Path(model_path)
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model checkpoint not found: {model_path}"
                )
            self.trainer.load(model_path)
            print(
                f"[AdaptiveRewardRunner] Loaded checkpoint: {model_path}"
            )
        else:
            print(
                "[WARNING] No trained checkpoint loaded. "
                "The Actor-Critic currently has random weights."
            )

        # ---------------------------------
        # 4. Wrapper (chỉ dùng PPO Actor LSTM)
        # ---------------------------------
        self.wrapper = AdaptiveRewardWrapper(
            model=self.model,
            reward_function=self.reward_function,
            alpha=alpha,
            device=self.device,
            min_weight_scale=ppo_config.min_weight_scale,
            max_weight_scale=ppo_config.max_weight_scale,
            max_weight=ppo_config.max_weight,
        )
        # Mốc chuẩn hóa trọng số cho input của LSTM: w / w_reference.
        self._weight_scale = np.maximum(
            np.abs(
                np.asarray(
                    self.reward_function.get_weights(), dtype=np.float64
                )
            ),
            1e-6,
        )

        # ---------------------------------
        # 5. Trạng thái nội bộ
        # ---------------------------------
        self.state_history = deque(maxlen=self.history_length)
        self._delta_history = deque(maxlen=self.history_length)
        self._per_env = []
        self._block_episodes = []
        self._pending_transition = None

        self.step_count = 0
        self.episode_count = 0
        self.last_result = None

        print("[AdaptiveRewardRunner] Initialized (PPO-only)")
        print(f"Device: {self.device}")
        print(f"History length: {self.history_length}")
        print(f"Model ratio: {self.wrapper.alpha}")
        print(f"Max relative log-step: {self.wrapper.max_delta}")
        print(f"Episode block (N): {self.episode_freq}")
        print(f"PPO n_steps: {self.trainer.config.n_steps}")

    # ==================================================
    # 1. Tích lũy thông tin từng bước của môi trường
    # ==================================================

    def _new_env_buffer(self):
        # Khởi tạo mô-men trước đó bằng 0 để bước đầu episode của meta-objective
        # khớp với TrajectoryTrackingReward (previous_tau được reset về 0).
        return {
            "feature_sum_sq": np.zeros((2, 6), dtype=np.float64),
            "objective_sum": np.zeros(6, dtype=np.float64),
            "count": 0,
            "prev_tau": np.zeros(2, dtype=np.float64),
            "prev_tau_command": np.zeros(2, dtype=np.float64),
        }

    def _ensure_env(self, index):
        while len(self._per_env) <= index:
            self._per_env.append(self._new_env_buffer())

    def observe_step(self, index, info):
        """Tích lũy 6 đặc trưng cho mỗi khớp và thống kê hiệu suất."""
        self._ensure_env(index)
        buf = self._per_env[index]

        e_q = info.get("e_q")
        e_dq = info.get("e_dq")
        e_ddq = info.get("e_ddq")
        if e_q is None or e_dq is None or e_ddq is None:
            return

        e_q = np.asarray(e_q, dtype=np.float64).reshape(-1)
        e_dq = np.asarray(e_dq, dtype=np.float64).reshape(-1)
        e_ddq = np.asarray(e_ddq, dtype=np.float64).reshape(-1)
        if e_q.shape != (2,) or e_dq.shape != (2,) or e_ddq.shape != (2,):
            return
        if not (
            np.all(np.isfinite(e_q))
            and np.all(np.isfinite(e_dq))
            and np.all(np.isfinite(e_ddq))
        ):
            return

        tau = info.get("tau")
        dq = info.get("dq")
        tau = (
            np.zeros(2, dtype=np.float64)
            if tau is None
            else np.asarray(tau, dtype=np.float64).reshape(-1)
        )
        dq = (
            np.zeros(2, dtype=np.float64)
            if dq is None
            else np.asarray(dq, dtype=np.float64).reshape(-1)
        )
        if tau.shape != (2,) or dq.shape != (2,):
            return
        if not (np.all(np.isfinite(tau)) and np.all(np.isfinite(dq))):
            return

        tau_command = info.get("tau_command_requested")
        tau_command = (
            tau
            if tau_command is None
            else np.asarray(tau_command, dtype=np.float64).reshape(-1)
        )
        if tau_command.shape != (2,):
            return
        if not np.all(np.isfinite(tau_command)):
            return

        cfg = self.reward_function.config
        position_scale = np.asarray(cfg.position_scale, dtype=np.float64)
        velocity_scale = np.asarray(cfg.velocity_scale, dtype=np.float64)
        acceleration_scale = np.asarray(
            cfg.acceleration_scale, dtype=np.float64
        )

        previous_tau = buf["prev_tau"]
        delta_tau = (
            tau - previous_tau
            if previous_tau is not None
            else np.zeros(2, dtype=np.float64)
        )
        previous_tau_command = buf["prev_tau_command"]
        delta_tau_command = (
            tau_command - previous_tau_command
            if previous_tau_command is not None
            else np.zeros(2, dtype=np.float64)
        )
        # Cùng nguồn tín hiệu với TrajectoryTrackingReward để meta-objective
        # phản ánh đúng chi phí độ mượt mà policy đang bị phạt.
        smoothness_delta = (
            delta_tau_command if cfg.smoothness_on_command else delta_tau
        )
        velocity_utilization = np.abs(dq) / DQ_LIMITS
        margin_excess = np.maximum(
            velocity_utilization - cfg.velocity_margin_fraction, 0.0
        )

        # (2, 6): mỗi khớp gồm 6 đặc trưng đã chuẩn hóa theo đúng thứ tự
        # [position, velocity, acceleration, torque, torque_smoothness,
        #  velocity_margin]. velocity_margin dùng đúng phần vượt ngưỡng an
        # toàn giống công thức reward/meta-objective.
        features = np.stack(
            [
                e_q / position_scale,
                e_dq / velocity_scale,
                e_ddq / acceleration_scale,
                np.abs(tau) / TORQUE_LIMITS,
                np.abs(smoothness_delta) / TORQUE_LIMITS,
                margin_excess,
            ],
            axis=1,
        )
        if not np.all(np.isfinite(features)):
            return

        buf["feature_sum_sq"] += features ** 2

        objective = np.array(
            [
                np.mean((e_q / position_scale) ** 2),
                np.mean((e_dq / velocity_scale) ** 2),
                np.mean((e_ddq / acceleration_scale) ** 2),
                np.mean((tau / TORQUE_LIMITS) ** 2),
                np.mean((smoothness_delta / TORQUE_LIMITS) ** 2),
                np.mean(margin_excess ** 2),
            ],
            dtype=np.float64,
        )
        buf["objective_sum"] += objective
        buf["count"] += 1
        buf["prev_tau"] = tau.copy()
        buf["prev_tau_command"] = tau_command.copy()

    def end_episode(self, index):
        """Chốt episode; trả về dict kết quả nếu đã đủ N episode."""
        self._ensure_env(index)
        buf = self._per_env[index]
        count = buf["count"]
        self._per_env[index] = self._new_env_buffer()

        if count == 0:
            return None

        self.episode_count += 1
        features = np.sqrt(buf["feature_sum_sq"] / count)  # (2, 6)

        # Meta reward của riêng episode này (cùng thang với block meta reward).
        episode_objective = buf["objective_sum"] / count  # (6,)
        episode_metrics = {
            "position_error_sq": float(episode_objective[0]),
            "velocity_error_sq": float(episode_objective[1]),
            "acceleration_error_sq": float(episode_objective[2]),
            "torque_cost_sq": float(episode_objective[3]),
            "torque_smoothness_sq": float(episode_objective[4]),
            "velocity_margin_sq": float(episode_objective[5]),
        }
        episode = {
            "features": features,
            "objective_sum": buf["objective_sum"],
            "timestep_count": count,
            "meta_reward": compute_adaptive_reward(episode_metrics),
        }
        self._block_episodes.append(episode)

        if len(self._block_episodes) >= self.episode_freq:
            return self._complete_block()
        return None

    # ==================================================
    # 2. Hoàn tất block N episode -> cập nhật trọng số
    # ==================================================

    def _complete_block(self):
        episodes = self._block_episodes

        # Tổng hợp đặc trưng RMS trên các episode trong block: (2, 6).
        features = np.sqrt(
            np.mean([ep["features"] ** 2 for ep in episodes], axis=0)
        )

        # Trung bình theo timestep trên toàn block: tổng chi phí / tổng số
        # timestep, không phụ thuộc độ dài từng episode.
        total_timesteps = sum(ep["timestep_count"] for ep in episodes)
        objective = (
            np.sum([ep["objective_sum"] for ep in episodes], axis=0)
            / float(total_timesteps)
        )  # (6,)
        metrics = {
            "position_error_sq": float(objective[0]),
            "velocity_error_sq": float(objective[1]),
            "acceleration_error_sq": float(objective[2]),
            "torque_cost_sq": float(objective[3]),
            "torque_smoothness_sq": float(objective[4]),
            "velocity_margin_sq": float(objective[5]),
        }
        adaptive_reward = compute_adaptive_reward(metrics)

        # Trạng thái 18 chiều: [trọng số hiện tại, đặc trưng khớp 1, khớp 2].
        current_weights = self.reward_function.get_weights()
        state = np.concatenate(
            [current_weights, features[0], features[1]]
        ).astype(np.float32)
        # Chuẩn hóa trọng số theo mốc ban đầu trước khi đưa vào LSTM; giữ
        # trạng thái gốc trong log để dễ đọc.
        model_state = self._normalize_state(state)
        # Chuỗi (1, 24): state hiện tại và 6 delta weights của lần quyết định trước.
        state_sequence = self.push_state(model_state)

        # Chốt transition trước đó (hành động trước đó nhận reward từ block
        # hiệu suất vừa quan sát), rồi cập nhật PPO nếu rollout đã đủ.
        ppo_stats = None
        if self._pending_transition is not None:
            (
                pending_state,
                pending_action,
                pending_log_prob,
                pending_value,
            ) = self._pending_transition
            next_value = self.trainer.get_value(state_sequence)
            self.trainer.store(
                pending_state,
                pending_action,
                pending_log_prob,
                pending_value,
                reward=adaptive_reward,
                done=False,
            )
            self._pending_transition = None

            if self.trainer.buffer.is_full():
                ppo_stats = self.trainer.update(last_value=next_value)
                self._save_checkpoint_if_needed()

        # Actor LSTM chọn 6 delta weights cho block kế tiếp.
        action, log_prob, value = self.trainer.select_action(
            state_sequence,
            deterministic=self.deterministic,
        )

        state_tensor = torch.as_tensor(
            state_sequence, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        result = self.wrapper.update(
            state_sequence=state_tensor,
            diagnostics=None,
            deterministic=self.deterministic,
            model_action=action,
            model_value=value,
            model_log_prob=log_prob,
        )

        # Severity của block để log (cùng thang đã chuẩn hóa như trước).
        severity_vector = np.sqrt(
            (features[0] ** 2 + features[1] ** 2) / 2.0
        )
        result["severities"] = {
            key: float(severity_vector[index])
            for index, key in enumerate(SEVERITY_KEYS)
        }

        # Ghi lại lần ra quyết định này: state hiện tại + 6 delta weights vừa
        # xuất, để lịch sử mới nhất được đưa vào LSTM ở block sau.
        self._commit_decision(model_state, action)

        # Transition mới: reward sẽ được điền khi block kế tiếp hoàn tất.
        self._pending_transition = (
            state_sequence.copy(),
            action.copy(),
            log_prob,
            value,
        )

        self.step_count += 1
        episodes_used = len(episodes)
        self._block_episodes = []

        result.update({
            "step": self.step_count,
            "state": state.copy(),
            "state_sequence": state_sequence.copy(),
            "deterministic": self.deterministic,
            "adaptive_reward": adaptive_reward,
            "block_metrics": dict(metrics),
            "episode_meta_rewards": [
                float(ep["meta_reward"]) for ep in episodes
            ],
            "episodes_used": episodes_used,
            "ppo_stats": ppo_stats,
            "ppo_update_count": self.trainer.update_count,
            "buffer_size": len(self.trainer.buffer),
        })
        self.last_result = result
        return result

    # ==================================================
    # 3. History buffer 3 trạng thái gần nhất
    # ==================================================

    def build_state(self, arm1_features, arm2_features):
        """Ghép trạng thái 18 chiều từ trọng số và đặc trưng hai khớp."""
        arm1 = np.asarray(arm1_features, dtype=np.float64)
        arm2 = np.asarray(arm2_features, dtype=np.float64)

        if arm1.shape != (6,):
            raise ValueError("arm1_features must have shape (6,).")
        if arm2.shape != (6,):
            raise ValueError("arm2_features must have shape (6,).")
        if not (
            np.all(np.isfinite(arm1)) and np.all(np.isfinite(arm2))
        ):
            raise ValueError("Features must contain finite values.")

        current_weights = self.reward_function.get_weights()
        state = np.concatenate([current_weights, arm1, arm2])
        return state.astype(np.float32)

    def _normalize_state(self, state):
        """Chuẩn hóa trạng thái 18 chiều cho LSTM.

        Trọng số được chia cho trọng số tham chiếu ban đầu để mọi trọng số
        nằm quanh 1.0 bất kể thang gốc (0.001 hay 12); các đặc trưng sai số
        đã được chuẩn hóa từ trước. Giá trị được kẹp trong [-10, 10].
        """
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        if state.shape != (18,):
            raise ValueError("state must have shape (18,).")

        normalized = state.copy()
        normalized[:6] = state[:6] / self._weight_scale
        return np.clip(normalized, -10.0, 10.0).astype(np.float32)

    def push_state(self, state):
        """Ghép history_length timestep thành chuỗi (T, 24).

        Mỗi timestep là ``[state 18 chiều, 6 delta weights]``. Delta là giá trị
        model đã xuất ở lần ra quyết định tương ứng. State hiện tại chưa được
        ghi vào history ở đây; ``_commit_decision`` sẽ ghi sau khi model xuất delta.
        """
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.shape != (18,):
            raise ValueError("state must have shape (18,).")

        if self.history_length > 1:
            window = list(self.state_history)[-(self.history_length - 1):]
        else:
            window = []
        while len(window) < self.history_length - 1:
            window.insert(0, window[0].copy() if window else state.copy())
        window.append(state.copy())

        deltas = list(self._delta_history)
        while len(deltas) < self.history_length:
            deltas.insert(0, np.zeros(6, dtype=np.float32))
        deltas = deltas[-self.history_length:]

        sequence = [
            np.concatenate([s, d]) for s, d in zip(window, deltas)
        ]
        return np.stack(sequence, axis=0).astype(np.float32)

    def _commit_decision(self, state, delta_weights):
        """Lưu state và 6 delta weights model vừa xuất vào history."""
        clipped_delta = np.clip(
            np.asarray(delta_weights, dtype=np.float32).reshape(6),
            ACTION_LOW,
            ACTION_HIGH,
        )
        self.state_history.append(
            np.asarray(state, dtype=np.float32).reshape(18).copy()
        )
        self._delta_history.append(clipped_delta.copy())

    # ==================================================
    # 4. API cập nhật thủ công (tương thích cũ)
    # ==================================================

    def step(
        self,
        arm1_errors,
        arm2_errors,
        diagnostics=None,
        deterministic=None,
    ):
        """Thực hiện một lần cập nhật Adaptive Reward từ đặc trưng 2 khớp."""
        self.step_count += 1
        state = self.build_state(arm1_errors, arm2_errors)
        model_state = self._normalize_state(state)
        state_sequence = self.push_state(model_state)
        use_deterministic = (
            self.deterministic
            if deterministic is None
            else bool(deterministic)
        )

        action, log_prob, value = self.trainer.select_action(
            state_sequence, deterministic=use_deterministic
        )
        state_tensor = torch.as_tensor(
            state_sequence, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        result = self.wrapper.update(
            state_sequence=state_tensor,
            diagnostics=diagnostics,
            deterministic=use_deterministic,
            model_action=action,
            model_value=value,
            model_log_prob=log_prob,
        )
        self._commit_decision(model_state, action)
        result.update({
            "step": self.step_count,
            "state": state.copy(),
            "state_sequence": state_sequence.copy(),
            "deterministic": use_deterministic,
        })
        self.last_result = result
        return result

    def update_from_errors(
        self,
        errors,
        diagnostics=None,
        deterministic=None,
    ):
        """Cập nhật từ một vector 6 đặc trưng (dùng cho cả hai khớp)."""
        errors = np.asarray(errors, dtype=np.float64)
        if errors.shape != (6,):
            raise ValueError("errors must have shape (6,).")
        if not np.all(np.isfinite(errors)):
            raise ValueError("errors must contain finite values.")
        return self.step(
            arm1_errors=errors,
            arm2_errors=errors.copy(),
            diagnostics=diagnostics,
            deterministic=deterministic,
        )

    # ==================================================
    # 5. Checkpoint, trạng thái và tiện ích
    # ==================================================

    def _save_checkpoint_if_needed(self):
        if self.checkpoint_path is not None:
            self.trainer.save(self.checkpoint_path)

    def finalize(self):
        """Lưu checkpoint cuối và trả về trạng thái hiện tại."""
        self._save_checkpoint_if_needed()
        if self.checkpoint_path is not None:
            print(
                "[AdaptiveRewardRunner] Saved checkpoint: "
                f"{self.checkpoint_path}"
            )
        return self.get_status()

    def get_weights(self):
        """Trả về 6 trọng số reward hiện tại."""
        return self.reward_function.get_weights()

    def set_weights(self, weights):
        """Thiết lập thủ công 6 trọng số reward."""
        self.reward_function.set_weights(weights)

    def reset(self):
        """Reset lịch sử trạng thái (không reset trọng số reward)."""
        self.state_history.clear()
        self._delta_history.clear()
        self.step_count = 0

    def get_status(self):
        """Lấy thông tin trạng thái hiện tại của Adaptive Reward."""
        return {
            "episode_count": self.episode_count,
            "step_count": self.step_count,
            "history_size": len(self.state_history),
            "current_weights": self.get_weights().copy(),
            "device": str(self.device),
            "alpha": self.wrapper.alpha,
            "episode_freq": self.episode_freq,
            "buffer_size": len(self.trainer.buffer),
            "ppo_updates": self.trainer.update_count,
            "adaptive_reward": (
                self.last_result.get("adaptive_reward")
                if self.last_result is not None
                else None
            ),
        }
