"""Callback theo dõi huấn luyện SAC: log episode, checkpoint và validation."""

import csv

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from src.config.path_config import ConfigPath
from src.evaluation.evaluator import evaluate_one_parameter_set

LOG_DIR = ConfigPath.LOG_DIR
CHECKPOINT_DIR = ConfigPath.CHECKPOINT_DIR
BEST_DIR = ConfigPath.BEST_DIR


class SACTrainingCallback(BaseCallback):
    """Callback định kỳ ghi tiến độ, lưu checkpoint và chạy validation.

    - Mỗi episode kết thúc: ghi một dòng vào ``logs/progress.csv``.
    - Mỗi ``checkpoint_freq`` bước: lưu model + VecNormalize vào ``checkpoints/``.
    - Mỗi ``eval_freq`` bước: đánh giá trên tập validation con; nếu mean return
      tốt hơn kỷ lục thì lưu ``best_model/``.
    """

    def __init__(
        self,
        validation_df,
        validation_subset_df,
        eval_freq,
        checkpoint_freq,
        verbose=1,
    ):
        super().__init__(verbose=verbose)
        self.validation_df = validation_df
        self.validation_subset_df = validation_subset_df
        self.eval_freq = int(eval_freq)
        self.checkpoint_freq = int(checkpoint_freq)
        self.last_eval_step = 0
        self.last_checkpoint_step = 0
        self.best_validation_return = -np.inf
        self.progress_path = LOG_DIR / "progress.csv"
        self.validation_history_path = LOG_DIR / "validation_history.csv"
        self.episode_count = 0
        self._initialize_csv_files()

    def _initialize_csv_files(self):
        """Tạo file CSV và ghi dòng tiêu đề cho tiến độ và lịch sử validation."""
        with open(
            self.progress_path, "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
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
            writer = csv.writer(f)
            writer.writerow([
                "timesteps",
                "validation_mean_return",
                "validation_std_return",
                "validation_mean_rmse_q1",
                "validation_mean_rmse_q2",
                "is_best",
            ])

    def _on_step(self):
        """Được gọi sau mỗi bước môi trường: log episode, checkpoint, validation."""
        # ----------------------------------------------------
        # Ghi log các episode đã hoàn thành.
        # ----------------------------------------------------
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if not done:
                continue
            episode_info = info.get("episode")
            if episode_info is None:
                continue

            self.episode_count += 1
            with open(
                self.progress_path, "a", newline="", encoding="utf-8"
            ) as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.episode_count,
                    self.num_timesteps,
                    info.get("pass_index", -1),
                    info.get("excel_trial", -1),
                    episode_info.get("r", np.nan),
                    episode_info.get("l", np.nan),
                ])

        # ----------------------------------------------------
        # Lưu checkpoint định kỳ (model + thống kê chuẩn hóa).
        # ----------------------------------------------------
        if self.num_timesteps - self.last_checkpoint_step >= self.checkpoint_freq:
            checkpoint_path = (
                CHECKPOINT_DIR / f"sac_{self.num_timesteps:012d}"
            )
            self.model.save(str(checkpoint_path))
            self.training_env.save(
                str(checkpoint_path.with_suffix(".vecnormalize.pkl"))
            )
            print(f"\n[ĐÃ LƯU CHECKPOINT] {checkpoint_path}")
            self.last_checkpoint_step = self.num_timesteps

        # ----------------------------------------------------
        # Chạy validation định kỳ.
        # ----------------------------------------------------
        if self.num_timesteps - self.last_eval_step >= self.eval_freq:
            self._run_validation()
            self.last_eval_step = self.num_timesteps

        return True

    def _run_validation(self):
        """Đánh giá trên tập con validation và lưu best model nếu cải thiện."""
        print(
            "\n"
            "==================================================\n"
            "XÁC THỰC\n"
            f"SỐ BƯỚC: {self.num_timesteps:,}\n"
            f"TẬP CON XÁC THỰC: {len(self.validation_subset_df):,}\n"
            "=================================================="
        )

        results = []
        for _, row in self.validation_subset_df.iterrows():
            result = evaluate_one_parameter_set(
                model=self.model,
                normalization_env=self.training_env,
                row=row,
                deterministic=True,
                save_trace=False,
            )
            results.append(result)

        result_df = pd.DataFrame(results)
        mean_return = float(result_df["episode_return"].mean())
        std_return = float(result_df["episode_return"].std())
        mean_rmse_q1 = float(result_df["rmse_q1"].mean())
        mean_rmse_q2 = float(result_df["rmse_q2"].mean())
        is_best = mean_return > self.best_validation_return

        # Cập nhật best model khi mean return validation tốt hơn kỷ lục.
        if is_best:
            self.best_validation_return = mean_return
            self.model.save(str(BEST_DIR / "best_model"))
            self.training_env.save(str(BEST_DIR / "best_vecnormalize.pkl"))
            result_df.to_csv(
                BEST_DIR / "best_validation_per_trial.csv", index=False
            )
            print("\n[MÔ HÌNH TỐT NHẤT MỚI]")

        with open(
            self.validation_history_path, "a", newline="", encoding="utf-8"
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
                self.num_timesteps,
                mean_return,
                std_return,
                mean_rmse_q1,
                mean_rmse_q2,
                int(is_best),
            ])

        print(f"Validation mean return : {mean_return:.6f}")
        print(f"Validation std return  : {std_return:.6f}")
        print(f"Validation RMSE q1     : {mean_rmse_q1:.6f}")
        print(f"Validation RMSE q2     : {mean_rmse_q2:.6f}")
        print(f"Best validation return : {self.best_validation_return:.6f}")
        print("==================================================\n")
