"""Tiêu chí hội tụ chung và early stopping cho thuật toán điều khiển.

Mixin được gộp vào ``TrainingCallback`` để sau mỗi lần validation định kỳ
đánh giá điểm hội tụ dùng chung (``selection_score``) và quyết định dừng
``model.learn`` khi policy đã hội tụ hoặc không còn cải thiện.
"""

import csv
import json
from collections import deque

import numpy as np


class TrainingEarlyStoppingMixin:
    """Đánh giá tiêu chí hội tụ chung và early stopping trong huấn luyện."""

    def _initialize_early_stopping(self):
        """Khởi tạo trạng thái, đường dẫn log và báo cáo hội tụ."""
        criteria = self.config.convergence
        self._convergence_criteria = criteria

        self.convergence_history_path = (
            self.paths.logs / "convergence_history.csv"
        )
        self.convergence_report_path = (
            self.paths.run_dir / "convergence_report.json"
        )

        self._validation_eval_count = 0
        self._recent_scores = deque(maxlen=criteria.window_evals)
        self._recent_terminated_fractions = deque(
            maxlen=criteria.window_evals
        )
        self._best_smoothed_score = np.inf
        self._evals_without_improvement = 0
        self._converged_streak = 0
        self._policy_early_stopped = False
        self._policy_early_stop_info = None
        self._latest_validation_metrics = None

        self._initialize_convergence_history_csv()

    def _initialize_convergence_history_csv(self):
        header = [
            "timesteps",
            "episodes",
            "validation_eval",
            "mean_score",
            "mean_return",
            "mean_rmse_q1",
            "mean_rmse_q2",
            "terminated_fraction",
            "smoothed_score",
            "smoothed_terminated_fraction",
            "best_smoothed_score",
            "converged_streak",
            "evals_without_improvement",
            "stop_reason",
        ]
        with open(
            self.convergence_history_path, "w", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow(header)

    def _smoothed_validation_values(self):
        """Trung bình trượt của cửa sổ validation gần nhất (nếu đủ mẫu)."""
        criteria = self._convergence_criteria
        if len(self._recent_scores) < criteria.window_evals:
            return None, None
        smoothed_score = float(np.mean(self._recent_scores))
        smoothed_terminated = float(
            np.mean(self._recent_terminated_fractions)
        )
        return smoothed_score, smoothed_terminated

    def _log_convergence_row(
        self,
        validation_metrics,
        smoothed_score,
        smoothed_terminated,
        stop_reason,
    ):
        best = (
            float(self._best_smoothed_score)
            if np.isfinite(self._best_smoothed_score)
            else np.nan
        )
        row = [
            int(self.num_timesteps),
            int(self.episode_count),
            int(self._validation_eval_count),
            float(validation_metrics["selection_score"]),
            float(validation_metrics["mean_return"]),
            float(validation_metrics["mean_rmse_q1"]),
            float(validation_metrics["mean_rmse_q2"]),
            float(validation_metrics["terminated_fraction"]),
            np.nan if smoothed_score is None else float(smoothed_score),
            (
                np.nan
                if smoothed_terminated is None
                else float(smoothed_terminated)
            ),
            best,
            int(self._converged_streak),
            int(self._evals_without_improvement),
            stop_reason,
        ]
        with open(
            self.convergence_history_path, "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow(row)

    def _stop_policy_early_stop(
        self,
        reason,
        validation_metrics,
        smoothed_score,
        smoothed_terminated,
    ):
        """Ghi nhận lý do dừng huấn luyện policy."""
        if self._policy_early_stopped:
            return
        self._policy_early_stopped = True

        criteria = self._convergence_criteria
        self._policy_early_stop_info = {
            "reason": str(reason),
            "timesteps": int(self.num_timesteps),
            "episodes": int(self.episode_count),
            "validation_evals": int(self._validation_eval_count),
            "selection_score": float(validation_metrics["selection_score"]),
            "mean_return": float(validation_metrics["mean_return"]),
            "mean_rmse_q1": float(validation_metrics["mean_rmse_q1"]),
            "mean_rmse_q2": float(validation_metrics["mean_rmse_q2"]),
            "terminated_fraction": float(
                validation_metrics["terminated_fraction"]
            ),
            "smoothed_score": (
                None if smoothed_score is None else float(smoothed_score)
            ),
            "smoothed_terminated_fraction": (
                None
                if smoothed_terminated is None
                else float(smoothed_terminated)
            ),
            "target_score": (
                None
                if criteria.target_score is None
                else float(criteria.target_score)
            ),
            "max_terminated_fraction": float(
                criteria.max_terminated_fraction
            ),
            "window_evals": int(criteria.window_evals),
            "streak_evals": int(criteria.streak_evals),
            "best_smoothed_score": (
                float(self._best_smoothed_score)
                if np.isfinite(self._best_smoothed_score)
                else None
            ),
            "evals_without_improvement": int(
                self._evals_without_improvement
            ),
            "patience_evals": int(criteria.patience_evals),
            "min_delta": float(criteria.min_delta),
        }

        if self.verbose:
            reason_text = (
                "điểm hội tụ đạt ngưỡng mục tiêu"
                if reason == "converged"
                else "điểm hội tụ không còn cải thiện"
            )
            print(
                "\n[POLICY EARLY STOP] "
                f"timestep={self.num_timesteps:,} | "
                f"episode={self.episode_count:,} | "
                f"lý do={reason} ({reason_text}) | "
                f"smoothed_score={smoothed_score:.6f} | "
                f"target_score={criteria.target_score} | "
                f"terminated_fraction={smoothed_terminated:.4f}"
            )

    def _check_policy_early_stop(self, validation_metrics):
        """Kiểm tra tiêu chí hội tụ sau mỗi lần validation.

        Trả về ``True`` nếu cần dừng ``model.learn``.
        """
        if self._policy_early_stopped:
            return True

        criteria = self._convergence_criteria
        self._validation_eval_count += 1
        self._latest_validation_metrics = {
            key: (
                bool(value)
                if key == "is_best"
                else float(value)
            )
            for key, value in validation_metrics.items()
        }

        self._recent_scores.append(
            float(validation_metrics["selection_score"])
        )
        self._recent_terminated_fractions.append(
            float(validation_metrics["terminated_fraction"])
        )
        smoothed_score, smoothed_terminated = (
            self._smoothed_validation_values()
        )

        if criteria.enabled and smoothed_score is not None:
            floor_ok = (
                self.episode_count >= criteria.min_episodes
                and self.num_timesteps >= criteria.min_timesteps
            )
            if floor_ok:
                if (
                    criteria.target_score is not None
                    and smoothed_score <= criteria.target_score
                    and smoothed_terminated
                    <= criteria.max_terminated_fraction
                ):
                    self._converged_streak += 1
                else:
                    self._converged_streak = 0

                if not np.isfinite(self._best_smoothed_score):
                    self._best_smoothed_score = smoothed_score
                    self._evals_without_improvement = 0
                elif (
                    smoothed_score
                    < self._best_smoothed_score - criteria.min_delta
                ):
                    self._best_smoothed_score = smoothed_score
                    self._evals_without_improvement = 0
                else:
                    self._evals_without_improvement += 1

                if self._converged_streak >= criteria.streak_evals:
                    self._stop_policy_early_stop(
                        "converged",
                        validation_metrics,
                        smoothed_score,
                        smoothed_terminated,
                    )
                elif (
                    criteria.enable_no_improvement
                    and self._evals_without_improvement
                    >= criteria.patience_evals
                ):
                    self._stop_policy_early_stop(
                        "no_improvement",
                        validation_metrics,
                        smoothed_score,
                        smoothed_terminated,
                    )

        stop_reason = (
            ""
            if self._policy_early_stop_info is None
            else self._policy_early_stop_info["reason"]
        )
        self._log_convergence_row(
            validation_metrics,
            smoothed_score,
            smoothed_terminated,
            stop_reason,
        )

        self._write_convergence_report(
            self._build_convergence_report(
                "early_stopped" if self._policy_early_stopped else "running"
            )
        )
        return self._policy_early_stopped

    def _build_convergence_report(self, status):
        info = self._policy_early_stop_info
        best = (
            float(self._best_smoothed_score)
            if np.isfinite(self._best_smoothed_score)
            else None
        )
        return {
            "criteria": self._convergence_criteria.as_dict(),
            "status": str(status),
            "stop_reason": None if info is None else info["reason"],
            "stop_info": None if info is None else dict(info),
            "timesteps": int(self.num_timesteps),
            "episodes": int(self.episode_count),
            "validation_evals": int(self._validation_eval_count),
            "best_smoothed_score": best,
            "latest_validation": (
                None
                if self._latest_validation_metrics is None
                else dict(self._latest_validation_metrics)
            ),
        }

    def _write_convergence_report(self, report):
        with open(
            self.convergence_report_path, "w", encoding="utf-8"
        ) as f:
            json.dump(report, f, indent=4)

    def policy_early_stop_summary(self):
        """Trả về thông tin early stopping của policy dạng JSON-serializable."""
        if self._policy_early_stop_info is None:
            return None
        return dict(self._policy_early_stop_info)

    def convergence_report(self):
        """Trả về báo cáo hội tụ hiện tại của policy."""
        if self._policy_early_stopped:
            status = "early_stopped"
        elif not self._convergence_criteria.enabled:
            status = "disabled"
        else:
            status = "running"
        return self._build_convergence_report(status)

    def finalize_convergence_report(self):
        """Ghi báo cáo hội tụ cuối cùng sau khi kết thúc huấn luyện."""
        if self._policy_early_stopped:
            status = "early_stopped"
        elif not self._convergence_criteria.enabled:
            status = "disabled"
        else:
            status = "max_episodes"
        report = self._build_convergence_report(status)
        self._write_convergence_report(report)
        return report
