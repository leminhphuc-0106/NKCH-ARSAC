"""Đánh giá một mô hình SAC trên các bộ tham số vật lý."""

import json

import numpy as np
import pandas as pd

from src.config.path_config import ConfigPath
from src.config.robot_config import DEFAULT_PARAMETER_NAMES
from src.config.training_config import ConfigTraining
from src.data.parameter_data import row_to_metadata, row_to_parameter_set
from src.env.robot_2r_env import Robot2REnv

EVALUATION_DIR = ConfigPath.EVALUATION_DIR
SEED = ConfigTraining.SEED


def evaluate_one_parameter_set(
    model,
    normalization_env,
    row,
    env=None,
    parameter_names=DEFAULT_PARAMETER_NAMES,
    deterministic=True,
    save_trace=False,
):
    """Chạy một episode đánh giá với bộ tham số của hàng ``row``.

    Tham số:
        model: mô hình SAC đã huấn luyện.
        normalization_env: ``VecNormalize`` đã lưu cùng mô hình (dùng để chuẩn hóa obs).
        row: một hàng DataFrame chứa tham số vật lý.
        env: môi trường dùng để đánh giá. Nếu ``None`` sẽ tự tạo ``Robot2REnv`` mới.
        parameter_names: tên 10 tham số vật lý.
        deterministic: ``True`` để dùng hành động trung bình (không lấy mẫu).
        save_trace: nếu ``True`` thì ghi chi tiết từng bước ra CSV.

    Trả về:
        dict chứa metadata, episode return và các chỉ số sai số (mean/max/RMSE).
    """
    params = row_to_parameter_set(row, parameter_names=parameter_names)
    metadata = row_to_metadata(row)

    owns_env = env is None
    if owns_env:
        env = Robot2REnv(
            parameter_set=params,
            pass_index=metadata["pass_index"],
            excel_trial=metadata["excel_trial"],
        )

    observation, info = env.reset(seed=SEED)

    episode_return = 0.0
    abs_position_error_sum = np.zeros(2)
    squared_position_error_sum = np.zeros(2)
    abs_velocity_error_sum = np.zeros(2)
    max_abs_position_error = np.zeros(2)
    steps = 0
    trace_rows = []
    terminated = False
    truncated = False

    # Lặp đến khi episode kết thúc (vi phạm giới hạn hoặc hết thời gian).
    while not (terminated or truncated):
        normalized_observation = normalization_env.normalize_obs(
            observation.copy()
        )
        action, _ = model.predict(
            normalized_observation, deterministic=deterministic
        )
        observation, reward, terminated, truncated, info = env.step(action)

        episode_return += float(reward)
        e_q = np.asarray(info["e_q"], dtype=np.float64)
        e_dq = np.asarray(info["e_dq"], dtype=np.float64)

        abs_position_error_sum += np.abs(e_q)
        squared_position_error_sum += e_q**2
        abs_velocity_error_sum += np.abs(e_dq)
        max_abs_position_error = np.maximum(
            max_abs_position_error, np.abs(e_q)
        )
        steps += 1

        if save_trace:
            trace_rows.append({
                "time": info["time"],
                "q1": info["q"][0],
                "q2": info["q"][1],
                "dq1": info["dq"][0],
                "dq2": info["dq"][1],
                "ddq1": info["ddq"][0],
                "ddq2": info["ddq"][1],
                "q_ref1": info["q_ref"][0],
                "q_ref2": info["q_ref"][1],
                "dq_ref1": info["dq_ref"][0],
                "dq_ref2": info["dq_ref"][1],
                "e_q1": info["e_q"][0],
                "e_q2": info["e_q"][1],
                "tau1": info["tau"][0],
                "tau2": info["tau"][1],
                "reward": reward,
            })

    if steps == 0:
        raise RuntimeError("Episode đánh giá kết thúc mà không có bước nào.")

    result = {
        **metadata,
        "episode_return": float(episode_return),
        "steps": int(steps),
        "mean_abs_error_q1": float(abs_position_error_sum[0] / steps),
        "mean_abs_error_q2": float(abs_position_error_sum[1] / steps),
        "rmse_q1": float(np.sqrt(squared_position_error_sum[0] / steps)),
        "rmse_q2": float(np.sqrt(squared_position_error_sum[1] / steps)),
        "mean_abs_velocity_error_q1": float(abs_velocity_error_sum[0] / steps),
        "mean_abs_velocity_error_q2": float(abs_velocity_error_sum[1] / steps),
        "max_abs_error_q1": float(max_abs_position_error[0]),
        "max_abs_error_q2": float(max_abs_position_error[1]),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }

    if save_trace:
        trace_dir = EVALUATION_DIR / "test_traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = trace_dir / (
            f"pass_{metadata['pass_index']:05d}"
            f"_trial_{metadata['excel_trial']:06d}.csv"
        )
        pd.DataFrame(trace_rows).to_csv(trace_path, index=False)

    if owns_env:
        env.close()
    return result


def evaluate_dataset(
    model,
    normalization_env,
    dataframe,
    dataset_name,
    parameter_names=DEFAULT_PARAMETER_NAMES,
    save_trace=False,
):
    """Đánh giá mô hình trên toàn bộ các hàng tham số của một tập dữ liệu.

    Ghi ra ``<dataset>_per_trial.csv`` (kết quả từng bộ) và
    ``<dataset>_summary.json`` (thống kê mean/std/min/max).
    """
    results = []
    total = len(dataframe)
    print(f"\nĐánh giá {dataset_name}: {total:,} bộ tham số")

    for i, (_, row) in enumerate(dataframe.iterrows(), start=1):
        result = evaluate_one_parameter_set(
            model=model,
            normalization_env=normalization_env,
            row=row,
            parameter_names=parameter_names,
            deterministic=True,
            save_trace=save_trace,
        )
        results.append(result)
        if i == 1 or i % 100 == 0 or i == total:
            print(
                f"[{dataset_name}] "
                f"{i:,}/{total:,} | "
                f"PASS INDEX={result['pass_index']} | "
                f"TRIAL={result['excel_trial']} | "
                f"Return={result['episode_return']:.4f}"
            )

    result_df = pd.DataFrame(results)
    result_df.to_csv(
        EVALUATION_DIR / f"{dataset_name.lower()}_per_trial.csv", index=False
    )

    if len(result_df) > 0:
        numeric_columns = [
            "episode_return",
            "mean_abs_error_q1",
            "mean_abs_error_q2",
            "rmse_q1",
            "rmse_q2",
            "max_abs_error_q1",
            "max_abs_error_q2",
        ]
        summary = {}
        for column in numeric_columns:
            summary[column] = {
                "mean": float(result_df[column].mean()),
                "std": float(result_df[column].std()),
                "min": float(result_df[column].min()),
                "max": float(result_df[column].max()),
            }
        summary["number_of_parameter_sets"] = len(result_df)
        with open(
            EVALUATION_DIR / f"{dataset_name.lower()}_summary.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(summary, f, indent=4)

        print(f"\n{dataset_name} mean return: "
              f"{result_df['episode_return'].mean():.6f}")
        print(f"{dataset_name} mean RMSE q1: "
              f"{result_df['rmse_q1'].mean():.6f}")
        print(f"{dataset_name} mean RMSE q2: "
              f"{result_df['rmse_q2'].mean():.6f}")

    return result_df
