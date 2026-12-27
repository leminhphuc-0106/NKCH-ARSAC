"""Đánh giá policy trên nhiều bộ tham số và lưu kết quả tổng hợp."""

import json

import pandas as pd

from src.evaluation.rollout import (
    evaluate_one_parameter_set,
    row_to_metadata,
    row_to_parameter_set,
)

SUMMARY_COLUMNS = [
    "episode_return",
    "mean_abs_error_q1",
    "mean_abs_error_q2",
    "rmse_q1",
    "rmse_q2",
    "mean_abs_velocity_error_q1",
    "mean_abs_velocity_error_q2",
    "max_abs_error_q1",
    "max_abs_error_q2",
]


def evaluate_dataset(
    model,
    normalization_env,
    dataframe,
    dataset_name,
    config,
    evaluation_dir,
    save_trace=False,
):
    """Đánh giá mô hình trên từng bộ tham số và lưu kết quả tổng hợp.

    Lặp qua từng hàng (mỗi bộ tham số vật lý), chạy ``evaluate_one_parameter_set``
    theo kiểu tất định, ghi CSV từng trial, rồi tính thống kê tổng hợp
    (mean/std/min/max) cho các cột trong ``SUMMARY_COLUMNS`` và lưu JSON.
    """
    results = []
    total = len(dataframe)

    print(f"\nĐang đánh giá {dataset_name}: {total:,} bộ tham số")

    for i, (_, row) in enumerate(dataframe.iterrows(), start=1):
        result = evaluate_one_parameter_set(
            model=model,
            normalization_env=normalization_env,
            row=row,
            config=config,
            evaluation_dir=evaluation_dir,
            deterministic=True,
            save_trace=save_trace,
        )
        results.append(result)

        # In tiến độ theo mốc để theo dõi tiến trình với tập lớn.
        if i == 1 or i % 100 == 0 or i == total:
            print(
                f"[{dataset_name}] {i:,}/{total:,} | "
                f"CHỈ SỐ PASS={result['pass_index']} | "
                f"TRIAL={result['excel_trial']} | "
                f"Return={result['episode_return']:.4f}"
            )

    result_df = pd.DataFrame(results)
    result_df.to_csv(
        evaluation_dir / f"{dataset_name.lower()}_per_trial.csv",
        index=False,
    )

    if len(result_df) == 0:
        return result_df

    # Thống kê tổng hợp cho từng chỉ số quan trọng.
    summary = {
        column: {
            "mean": float(result_df[column].mean()),
            "std": float(result_df[column].std()),
            "min": float(result_df[column].min()),
            "max": float(result_df[column].max()),
        }
        for column in SUMMARY_COLUMNS
    }
    summary["number_of_parameter_sets"] = len(result_df)

    with open(
        evaluation_dir / f"{dataset_name.lower()}_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=4)

    print(f"\n{dataset_name} return trung bình: "
          f"{result_df['episode_return'].mean():.6f}")
    print(f"{dataset_name} RMSE q1 trung bình: "
          f"{result_df['rmse_q1'].mean():.6f}")
    print(f"{dataset_name} RMSE q2 trung bình: "
          f"{result_df['rmse_q2'].mean():.6f}")

    return result_df


__all__ = [
    "evaluate_dataset",
    "evaluate_one_parameter_set",
    "row_to_metadata",
    "row_to_parameter_set",
]
