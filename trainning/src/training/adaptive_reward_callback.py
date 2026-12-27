"""Callback tích hợp Adaptive Reward Agent vào quá trình huấn luyện robot.

Callback chỉ chuyển dữ liệu ``info`` mỗi bước và tín hiệu kết thúc episode
cho ``AdaptiveRewardRunner``. Runner tự tổng hợp thông tin theo block N
episode, cập nhật 6 trọng số reward, huấn luyện PPO cho Actor-Critic LSTM và
ghi log/checkpoint. Trọng số được giữ cố định trong suốt mỗi episode.
"""

import csv
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from adaptive_reward.runner import AdaptiveRewardRunner
from src.environment.reward import TrajectoryTrackingReward


WEIGHT_NAMES = (
    "position_weight",
    "velocity_weight",
    "acceleration_weight",
    "torque_weight",
    "torque_smoothness_weight",
    "velocity_margin_weight",
)

SEVERITY_KEYS = (
    "position",
    "velocity",
    "acceleration",
    "torque",
    "torque_smoothness",
    "velocity_margin",
)

METRIC_KEYS = (
    "position_error_sq",
    "velocity_error_sq",
    "acceleration_error_sq",
    "torque_cost_sq",
    "torque_smoothness_sq",
    "velocity_margin_sq",
)


class AdaptiveRewardCallback(BaseCallback):
    """Gọi Runner sau khi thu thập đủ block N episode."""

    def __init__(self, config, paths, verbose=1):
        super().__init__(verbose=verbose)
        self._finalized = False

        # Dùng chung RewardConfig với môi trường huấn luyện: cập nhật trọng số
        # bên trong runner có hiệu lực ngay cho các episode tiếp theo.
        self.reward_function = TrajectoryTrackingReward(config.reward_config)

        device = None if config.device == "auto" else config.device
        alpha = float(config.adaptive_reward_alpha)
        if config.adaptive_reward_model_path is None:
            print(
                "[AdaptiveReward] Không có checkpoint Actor-Critic; "
                f"dùng LSTM khởi tạo ngẫu nhiên (alpha={alpha})."
            )

        checkpoint_path = paths.run_dir / "adaptive_reward_model.pt"

        self.runner = AdaptiveRewardRunner(
            reward_function=self.reward_function,
            model_path=config.adaptive_reward_model_path,
            device=device,
            alpha=alpha,
            ppo_config=config.adaptive_reward_ppo,
            episode_freq=int(config.adaptive_reward_freq),
            checkpoint_path=checkpoint_path,
            seed=config.seed,
        )

        self.weights_path = paths.logs / "reward_weights.csv"
        self._initialize_csv()

        # Early stopping của Adaptive Reward: chỉ dừng việc cập nhật trọng số,
        # không dừng quá trình huấn luyện policy robot.
        self.early_stop_enabled = bool(
            config.adaptive_reward_early_stop_enabled
        )
        self.early_stop_window = int(
            config.adaptive_reward_early_stop_window
        )
        self.early_stop_target_meta_reward = (
            None
            if config.adaptive_reward_early_stop_target_reward is None
            else float(config.adaptive_reward_early_stop_target_reward)
        )
        self.early_stop_patience = int(
            config.adaptive_reward_early_stop_patience
        )
        self.early_stop_min_delta = float(
            config.adaptive_reward_early_stop_min_delta
        )
        self.early_stop_min_ppo_updates = int(
            getattr(
                config,
                "adaptive_reward_early_stop_min_ppo_updates",
                0,
            )
        )

        # Cửa sổ trượt gồm meta reward của ``window`` episode gần nhất.
        self._recent_episode_meta_rewards = deque(
            maxlen=self.early_stop_window
        )
        self._episodes_seen = 0
        self._best_mean_meta_reward = -np.inf
        self._evals_without_improvement = 0
        self._early_stopped = False
        self.early_stop_info = None
        self.early_stop_log_path = (
            paths.logs / "adaptive_reward_early_stop.csv"
        )
        if self.early_stop_enabled:
            self._initialize_early_stop_csv()

    def _initialize_csv(self):
        header = ["timesteps", "episodes", "updates", "adaptive_reward"]
        header += list(METRIC_KEYS)
        header += [
            "ppo_updates",
            "ppo_policy_loss",
            "ppo_value_loss",
            "ppo_entropy",
            "ppo_approx_kl",
            "buffer_size",
        ]
        header += [f"weight_{name}" for name in WEIGHT_NAMES]
        header += [f"model_delta_{name}" for name in WEIGHT_NAMES]
        header += [f"final_delta_{name}" for name in WEIGHT_NAMES]
        header += [f"severity_{key}" for key in SEVERITY_KEYS]

        with open(
            self.weights_path, "w", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow(header)

    def _log_update(self, result):
        metrics = result.get("block_metrics", {})
        ppo_stats = result.get("ppo_stats") or {}

        row = [
            self.num_timesteps,
            self.runner.episode_count,
            self.runner.step_count,
            float(result["adaptive_reward"]),
        ]
        row += [float(metrics.get(key, np.nan)) for key in METRIC_KEYS]
        row += [
            int(result.get("ppo_update_count", 0)),
            float(ppo_stats.get("policy_loss", np.nan)),
            float(ppo_stats.get("value_loss", np.nan)),
            float(ppo_stats.get("entropy", np.nan)),
            float(ppo_stats.get("approx_kl", np.nan)),
            int(result.get("buffer_size", 0)),
        ]
        row += [float(value) for value in result["new_weights"]]
        row += [float(value) for value in result["model_delta"]]
        row += [float(value) for value in result["final_delta"]]

        severities = result.get("severities", {})
        row += [
            float(severities.get(key, np.nan)) for key in SEVERITY_KEYS
        ]

        with open(
            self.weights_path, "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow(row)

    def _initialize_early_stop_csv(self):
        header = [
            "timesteps",
            "episodes",
            "updates",
            "reason",
            "mean_meta_reward",
            "window_size",
            "target_meta_reward",
            "best_mean_meta_reward",
            "evals_without_improvement",
            "patience",
            "min_delta",
        ]
        header += [f"weight_{name}" for name in WEIGHT_NAMES]

        with open(
            self.early_stop_log_path, "w", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow(header)

    def _record_episode_meta_rewards(self, result):
        """Ghi meta reward của các episode trong block vừa hoàn tất."""
        for value in result.get("episode_meta_rewards", []):
            value = float(value)
            if np.isfinite(value):
                self._recent_episode_meta_rewards.append(value)
                self._episodes_seen += 1

    def _window_mean_meta_reward(self):
        """Trung bình meta reward của ``window`` episode gần nhất."""
        if (
            len(self._recent_episode_meta_rewards)
            < self.early_stop_window
        ):
            return None
        return float(np.mean(self._recent_episode_meta_rewards))

    def _ppo_has_trained_enough(self):
        """True nếu PPO đã thực hiện đủ số lần cập nhật tối thiểu."""
        if self.early_stop_min_ppo_updates <= 0:
            return True
        return (
            self.runner.trainer.update_count
            >= self.early_stop_min_ppo_updates
        )

    def _check_target_reached(self, result):
        """Điều kiện 1: Mean meta reward đạt hoặc vượt ngưỡng mục tiêu."""
        if not self.early_stop_enabled:
            return False
        if not self._ppo_has_trained_enough():
            return False
        if self.early_stop_target_meta_reward is None:
            return False

        mean_meta_reward = self._window_mean_meta_reward()
        if mean_meta_reward is None:
            return False
        if mean_meta_reward >= self.early_stop_target_meta_reward:
            self._stop_adaptive(
                reason="target_meta_reward_reached",
                mean_meta_reward=mean_meta_reward,
                result=result,
            )
            return True
        return False

    def _check_no_improvement(self, result):
        """Điều kiện 2: Mean meta reward không cải thiện qua các lần đánh giá."""
        if not self.early_stop_enabled:
            return False
        if not self._ppo_has_trained_enough():
            return False

        mean_meta_reward = self._window_mean_meta_reward()
        if mean_meta_reward is None:
            return False

        if (
            mean_meta_reward
            > self._best_mean_meta_reward + self.early_stop_min_delta
        ):
            self._best_mean_meta_reward = mean_meta_reward
            self._evals_without_improvement = 0
            return False

        self._evals_without_improvement += 1
        if self._evals_without_improvement >= self.early_stop_patience:
            self._stop_adaptive(
                reason="no_improvement",
                mean_meta_reward=mean_meta_reward,
                result=result,
            )
            return True
        return False

    def _stop_adaptive(self, reason, mean_meta_reward, result=None):
        """Đóng băng trọng số reward và ghi log thời điểm/nguyên nhân dừng."""
        if self._early_stopped:
            return
        self._early_stopped = True

        # Khôi phục trọng số cũ của block vừa đánh giá để giữ cố định 6 trọng
        # số tại thời điểm early stopping (hủy cập nhật vừa rồi).
        if result is not None and "old_weights" in result:
            self.reward_function.set_weights(
                np.asarray(result["old_weights"], dtype=np.float64)
            )

        weights = self.reward_function.get_weights()
        self.early_stop_info = {
            "timesteps": int(self.num_timesteps),
            "episodes": int(self._episodes_seen),
            "updates": int(self.runner.step_count),
            "reason": str(reason),
            "mean_meta_reward": float(mean_meta_reward),
            "window_size": int(self.early_stop_window),
            "target_meta_reward": self.early_stop_target_meta_reward,
            "best_mean_meta_reward": (
                float(self._best_mean_meta_reward)
                if np.isfinite(self._best_mean_meta_reward)
                else None
            ),
            "evals_without_improvement": int(
                self._evals_without_improvement
            ),
            "patience": int(self.early_stop_patience),
            "min_delta": float(self.early_stop_min_delta),
            "weights": weights.copy(),
        }
        self._log_early_stop()

        if self.verbose:
            reason_text = (
                "Mean meta reward đạt ngưỡng mục tiêu"
                if reason == "target_meta_reward_reached"
                else "Mean meta reward không còn cải thiện"
            )
            weights_text = ", ".join(
                f"{name}={value:.4f}"
                for name, value in zip(WEIGHT_NAMES, weights)
            )
            print(
                "\n[ADAPTIVE REWARD EARLY STOP] "
                f"timestep={self.num_timesteps:,} | "
                f"episode={self._episodes_seen:,} | "
                f"lý do={reason} ({reason_text}) | "
                f"mean_meta_reward={mean_meta_reward:.4f} | "
                f"giữ cố định: {weights_text}"
            )

    def _log_early_stop(self):
        info = self.early_stop_info
        if info is None:
            return
        row = [
            info["timesteps"],
            info["episodes"],
            info["updates"],
            info["reason"],
            info["mean_meta_reward"],
            info["window_size"],
            np.nan if info["target_meta_reward"] is None
            else info["target_meta_reward"],
            np.nan if info["best_mean_meta_reward"] is None
            else info["best_mean_meta_reward"],
            info["evals_without_improvement"],
            info["patience"],
            info["min_delta"],
        ]
        row += [float(value) for value in info["weights"]]
        with open(
            self.early_stop_log_path, "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow(row)

    def early_stop_summary(self):
        """Trả về thông tin early stopping dạng JSON-serializable."""
        if self.early_stop_info is None:
            return None
        info = dict(self.early_stop_info)
        info["weights"] = [float(value) for value in info["weights"]]
        return info

    def _print_update(self, result):
        weights = ", ".join(
            f"{name}={value:.4f}"
            for name, value in zip(
                WEIGHT_NAMES, result["new_weights"]
            )
        )
        message = (
            f"\n[ADAPTIVE REWARD] timestep={self.num_timesteps:,} | "
            f"episode={self.runner.episode_count:,} | "
            f"cập nhật #{self.runner.step_count} | "
            f"meta_reward={result['adaptive_reward']:.4f} | {weights}"
        )
        ppo_stats = result.get("ppo_stats")
        if ppo_stats is not None:
            message += (
                f" | PPO #{ppo_stats['ppo_updates']} "
                f"pi_loss={ppo_stats['policy_loss']:.4f} "
                f"v_loss={ppo_stats['value_loss']:.4f} "
                f"ent={ppo_stats['entropy']:.4f}"
            )
        print(message)

    def _on_step(self):
        if self._early_stopped:
            return True

        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones")
        if dones is None:
            return True

        for index, info in enumerate(infos):
            self.runner.observe_step(index, info)
            if bool(dones[index]):
                result = self.runner.end_episode(index)
                if result is not None:
                    # Meta reward của các episode vừa xong được đưa vào cửa sổ
                    # trượt để đánh giá early stopping tại mỗi lần cập nhật.
                    self._record_episode_meta_rewards(result)
                    if self._check_target_reached(result):
                        return True
                    if self._check_no_improvement(result):
                        return True
                    if self.verbose:
                        self._print_update(result)
                    self._log_update(result)

        return True

    def finalize(self):
        """Lưu checkpoint Actor-Critic LSTM (gọi khi kết thúc huấn luyện)."""
        if not self._finalized:
            self.runner.finalize()
            self._finalized = True

    def on_training_end(self):
        super().on_training_end()
        self.finalize()
