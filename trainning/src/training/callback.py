"""Callback ghi log, lưu checkpoint và kiểm định trong quá trình huấn luyện.

Phần việc được tách thành các mixin nhỏ:

- ``TrainingLoggingMixin`` ghi episode/metrics ra CSV và terminal.
- ``TrainingCheckpointMixin`` lưu checkpoint định kỳ.
- ``TrainingValidationMixin`` chạy validation và lưu best model.
- ``TrainingEarlyStoppingMixin`` đánh giá tiêu chí hội tụ chung và dừng sớm.
"""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from src.training.checkpointing import TrainingCheckpointMixin
from src.training.early_stopping import TrainingEarlyStoppingMixin
from src.training.logging import TrainingLoggingMixin
from src.training.validation import TrainingValidationMixin


class TrainingCallback(
    TrainingLoggingMixin,
    TrainingCheckpointMixin,
    TrainingValidationMixin,
    TrainingEarlyStoppingMixin,
    BaseCallback,
):
    """Callback tổng hợp: logging, checkpoint, validation và early stopping.

    Kế thừa các mixin ghi log, lưu checkpoint, kiểm định và đánh giá hội tụ,
    cùng ``BaseCallback`` của Stable-Baselines3. Mỗi bước huấn luyện,
    ``_on_step`` quyết định có ghi log, lưu checkpoint hay chạy validation dựa
    trên các chu kỳ trong ``config``; sau validation sẽ kiểm tra tiêu chí hội
    tụ chung và trả về ``False`` để dừng ``learn`` nếu cần.
    """

    def __init__(
        self,
        validation_subset_df,
        config,
        paths,
        verbose=1,
    ):
        """Khởi tạo callback ghi log, lưu checkpoint và kiểm định mô hình."""
        super().__init__(verbose=verbose)
        self.validation_subset_df = validation_subset_df
        self.config = config
        self.paths = paths

        self.last_eval_step = 0
        self.last_checkpoint_step = 0
        self.last_metrics_step = 0
        self.last_episode_log_step = 0
        # Điểm chọn mô hình tốt nhất: return lớn nhất, score (RMSE) nhỏ nhất.
        self.best_validation_return = -np.inf
        self.best_validation_score = np.inf
        self.episode_count = 0

        # Đường dẫn các file log CSV.
        self.progress_path = paths.logs / "progress.csv"
        self.validation_history_path = paths.logs / "validation_history.csv"
        self.metrics_path = paths.logs / "training_metrics.csv"

        # Thống kê của các episode kết thúc trong khoảng log hiện tại.
        self.recent_returns = []
        self.recent_lengths = []
        self.recent_reward_terms = {
            "position_cost": [],
            "velocity_cost": [],
            "acceleration_cost": [],
            "torque_cost": [],
            "torque_smoothness_cost": [],
            "velocity_margin_cost": [],
        }

        self._initialize_csv_files()
        self._initialize_early_stopping()

    def _on_step(self):
        """Xử lý log, checkpoint và kiểm định định kỳ sau mỗi bước."""
        self._log_episodes()

        if (
            self.num_timesteps - self.last_metrics_step
            >= self.config.metrics_log_freq
        ):
            self._log_metrics()
            self.last_metrics_step = self.num_timesteps

        if (
            self.num_timesteps - self.last_checkpoint_step
            >= self.config.checkpoint_freq
        ):
            self._save_checkpoint()
            self.last_checkpoint_step = self.num_timesteps

        if self.num_timesteps - self.last_eval_step >= self.config.eval_freq:
            self.last_eval_step = self.num_timesteps
            validation_metrics = self._run_validation()
            if self._check_policy_early_stop(validation_metrics):
                return False

        return True
