"""Ghi log episode và chỉ số huấn luyện ra terminal/CSV."""

import csv

import numpy as np


class TrainingLoggingMixin:
    """Các phương thức ghi log dùng chung cho callback huấn luyện."""

    def _initialize_csv_files(self):
        """Tạo các file CSV và ghi hàng tiêu đề cho log huấn luyện."""
        with open(
            self.progress_path, "w", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow([
                "episode",
                "timesteps",
                "pass_index",
                "excel_trial",
                "episode_return",
                "episode_length",
            ])

        with open(
            self.validation_history_path, "w", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow([
                "timesteps",
                "validation_mean_return",
                "validation_std_return",
                "validation_mean_rmse_q1",
                "validation_mean_rmse_q2",
                "validation_terminated_fraction",
                "validation_selection_score",
                "is_best",
            ])

        with open(self.metrics_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "timesteps",
                "episodes_total",
                "episodes_in_window",
                "mean_reward",
                "max_reward",
                "min_reward",
                "mean_episode_length",
                "actor_loss",
                "critic_loss",
                "ent_coef",
                "ent_coef_loss",
                "learning_rate",
                "mean_position_cost",
                "mean_velocity_cost",
                "mean_acceleration_cost",
                "mean_torque_cost",
                "mean_torque_smoothness_cost",
                "mean_velocity_margin_cost",
            ])

    def _log_episodes(self):
        """Ghi thông tin return và độ dài của các episode vừa kết thúc."""
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        if dones is None:
            return

        for done, info in zip(dones, infos):
            episode_info = info.get("episode")
            if not done or episode_info is None:
                continue

            self.episode_count += 1
            pass_index = info.get("pass_index", -1)
            excel_trial = info.get("excel_trial", -1)
            episode_return = episode_info.get("r", np.nan)
            episode_length = episode_info.get("l", np.nan)

            self.recent_returns.append(float(episode_return))
            self.recent_lengths.append(float(episode_length))
            for key in self.recent_reward_terms:
                value = episode_info.get(key, np.nan)
                if value is not None and np.isfinite(value):
                    self.recent_reward_terms[key].append(float(value))

            if self.num_timesteps - self.last_episode_log_step >= 1000:
                print(
                    f"\n[EPISODE HUẤN LUYỆN {self.episode_count:,}] "
                    f"TIMESTEP={self.num_timesteps:,} | "
                    f"CHỈ SỐ PASS={pass_index} | "
                    f"EXCEL TRIAL={excel_trial} | "
                    f"RETURN={episode_return:.6f}"
                )
                self.last_episode_log_step = self.num_timesteps

            with open(
                self.progress_path, "a", newline="", encoding="utf-8"
            ) as f:
                csv.writer(f).writerow([
                    self.episode_count,
                    self.num_timesteps,
                    pass_index,
                    excel_trial,
                    episode_return,
                    episode_length,
                ])

    def _latest_logged(self, *keys):
        """Đọc giá trị mới nhất đã được SB3 ghi vào logger."""
        for key in keys:
            value = self.model.logger.name_to_value.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return np.nan
        return np.nan

    def _log_metrics(self):
        """In và lưu loss/reward/chỉ số quan trọng theo chu kỳ timestep."""
        returns = self.recent_returns
        lengths = self.recent_lengths
        window = len(returns)

        def mean(values):
            return float(np.mean(values)) if values else np.nan

        row = {
            "timesteps": self.num_timesteps,
            "episodes_total": self.episode_count,
            "episodes_in_window": window,
            "mean_reward": mean(returns),
            "max_reward": float(np.max(returns)) if returns else np.nan,
            "min_reward": float(np.min(returns)) if returns else np.nan,
            "mean_episode_length": mean(lengths),
            "actor_loss": self._latest_logged("train/actor_loss"),
            "critic_loss": self._latest_logged("train/critic_loss"),
            "ent_coef": self._latest_logged("train/ent_coef"),
            "ent_coef_loss": self._latest_logged("train/ent_coef_loss"),
            "learning_rate": self._latest_logged("train/learning_rate"),
        }
        for key, values in self.recent_reward_terms.items():
            row[f"mean_{key}"] = mean(values)

        def fmt(value, digits=4):
            return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}"

        print(
            f"[CHỈ SỐ {row['timesteps']:,}] "
            f"episode={row['episodes_total']:,} "
            f"(cửa sổ={window}) | "
            f"reward(tb)={fmt(row['mean_reward'])} | "
            f"độ dài(tb)={fmt(row['mean_episode_length'], 1)} | "
            f"actor_loss={fmt(row['actor_loss'])} | "
            f"critic_loss={fmt(row['critic_loss'])} | "
            f"ent_coef={fmt(row['ent_coef'])} | "
            f"ent_coef_loss={fmt(row['ent_coef_loss'])} | "
            f"lr={fmt(row['learning_rate'], 6)}"
        )

        with open(
            self.metrics_path, "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow([row[column] for column in [
                "timesteps",
                "episodes_total",
                "episodes_in_window",
                "mean_reward",
                "max_reward",
                "min_reward",
                "mean_episode_length",
                "actor_loss",
                "critic_loss",
                "ent_coef",
                "ent_coef_loss",
                "learning_rate",
                "mean_position_cost",
                "mean_velocity_cost",
                "mean_acceleration_cost",
                "mean_torque_cost",
                "mean_torque_smoothness_cost",
                "mean_velocity_margin_cost",
            ]])

        self.recent_returns = []
        self.recent_lengths = []
        for values in self.recent_reward_terms.values():
            values.clear()

    def flush_metrics(self):
        """Ghi nốt các chỉ số còn lại khi kết thúc huấn luyện."""
        if (
            self.recent_returns
            or self.last_metrics_step != self.num_timesteps
        ):
            self._log_metrics()
            self.last_metrics_step = self.num_timesteps
