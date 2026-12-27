"""Kiểm định định kỳ và lưu mô hình tốt nhất trong quá trình huấn luyện."""

import csv

import pandas as pd

from src.evaluation import evaluate_one_parameter_set


class TrainingValidationMixin:
    """Phương thức chạy validation và chọn best model cho callback."""

    def _run_validation(self):
        """Đánh giá policy trên tập validation và lưu mô hình tốt nhất."""
        print(
            "\n"
            "==================================================\n"
            "KIỂM ĐỊNH\n"
            f"TIMESTEP: {self.num_timesteps:,}\n"
            f"TẬP KIỂM ĐỊNH: {len(self.validation_subset_df):,}\n"
            "=================================================="
        )

        results = [
            evaluate_one_parameter_set(
                model=self.model,
                normalization_env=self.training_env,
                row=row,
                config=self.config,
                evaluation_dir=self.paths.evaluation,
                deterministic=True,
                save_trace=False,
            )
            for _, row in self.validation_subset_df.iterrows()
        ]

        result_df = pd.DataFrame(results)
        mean_return = float(result_df["episode_return"].mean())
        # ddof=0 để tập một mẫu vẫn cho độ lệch chuẩn 0 thay vì NaN.
        std_return = float(result_df["episode_return"].std(ddof=0))
        mean_rmse_q1 = float(result_df["rmse_q1"].mean())
        mean_rmse_q2 = float(result_df["rmse_q2"].mean())
        mean_rmse = 0.5 * (mean_rmse_q1 + mean_rmse_q2)
        terminated_fraction = float(result_df["terminated"].mean())

        # Chọn model theo chất lượng bám quỹ đạo thay vì return. Episode
        # terminated (vi phạm giới hạn) bị phạt nặng để không chọn nhầm policy
        # "chết sớm" có return cao giả tạo như corrected_v1.
        selection_score = mean_rmse + 10.0 * terminated_fraction

        is_best = selection_score < self.best_validation_score
        if is_best:
            self.best_validation_score = selection_score
            self.best_validation_return = mean_return
            self.model.save(str(self.paths.best / "best_model"))
            self.training_env.save(
                str(self.paths.best / "best_vecnormalize.pkl")
            )
            result_df.to_csv(
                self.paths.best / "best_validation_per_trial.csv",
                index=False,
            )
            print("\n[MÔ HÌNH TỐT NHẤT MỚI]")

        with open(
            self.validation_history_path, "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow([
                self.num_timesteps,
                mean_return,
                std_return,
                mean_rmse_q1,
                mean_rmse_q2,
                terminated_fraction,
                selection_score,
                int(is_best),
            ])

        print(f"Return trung bình kiểm định : {mean_return:.6f}")
        print(f"Độ lệch chuẩn return        : {std_return:.6f}")
        print(f"RMSE q1 kiểm định           : {mean_rmse_q1:.6f}")
        print(f"RMSE q2 kiểm định           : {mean_rmse_q2:.6f}")
        print(f"Tỉ lệ kết thúc sớm          : {terminated_fraction * 100:.1f}%")
        print(f"Điểm chọn mô hình (RMSE)    : {selection_score:.6f}")
        print(f"Điểm chọn tốt nhất          : {self.best_validation_score:.6f}")
        print("==================================================\n")

        return {
            "mean_return": float(mean_return),
            "std_return": float(std_return),
            "mean_rmse_q1": float(mean_rmse_q1),
            "mean_rmse_q2": float(mean_rmse_q2),
            "mean_rmse": float(mean_rmse),
            "terminated_fraction": float(terminated_fraction),
            "selection_score": float(selection_score),
            "is_best": bool(is_best),
        }
