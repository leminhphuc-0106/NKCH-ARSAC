"""Chạy một episode đánh giá cho một bộ tham số vật lý."""

import numpy as np
import pandas as pd

from src.config.env_config import PARAMETER_NAMES
from src.environment import Robot2REnv


def row_to_parameter_set(row):
    """Chuyển một hàng dữ liệu thành bộ tham số vật lý hợp lệ của robot.

    Đọc các cột ``Value_<name>`` cho từng tham số trong ``PARAMETER_NAMES`` và
    kiểm tra giá trị phải hữu hạn.
    """
    params = {}
    for name in PARAMETER_NAMES:
        column = f"Value_{name}"
        value = float(row[column])
        if not np.isfinite(value):
            raise ValueError(f"Invalid value for {column}")
        params[name] = value
    return params


def row_to_metadata(row):
    """Trích xuất thông tin trial và nguồn dữ liệu từ một hàng.

    Trả về ``pass_index``, ``Trial`` (Excel) và ``source_excel_row`` để truy vết
    kết quả về đúng dòng dữ liệu gốc.
    """
    return {
        "pass_index": int(row["pass_index"]),
        "excel_trial": int(row["Trial"]),
        "source_excel_row": int(row["source_excel_row"]),
    }


def evaluate_one_parameter_set(
    model,
    normalization_env,
    row,
    config,
    evaluation_dir,
    deterministic=True,
    save_trace=False,
):
    """Chạy một episode đánh giá và tính các chỉ số bám quỹ đạo.

    Dựng môi trường ``Robot2REnv(...)`` với bộ tham số của hàng dữ liệu, chạy
    đến khi kết thúc, rồi tổng hợp sai số vị trí/vận tốc của hai khớp
    (mean abs, RMSE, max abs) và return của episode.
    """
    params = row_to_parameter_set(row)
    metadata = row_to_metadata(row)

    # Môi trường đánh giá dùng đúng reward/config và metadata của trial.
    env = Robot2REnv(
        parameter_set=params,
        pass_index=metadata["pass_index"],
        excel_trial=metadata["excel_trial"],
        reward_config=config.reward_config,
    )

    observation, info = env.reset(seed=config.seed)

    # Bộ tích lũy chỉ số trong episode.
    episode_return = 0.0
    abs_position_error_sum = np.zeros(2)
    squared_position_error_sum = np.zeros(2)
    abs_velocity_error_sum = np.zeros(2)
    max_abs_position_error = np.zeros(2)
    steps = 0
    trace_rows = []
    terminated = False
    truncated = False

    while not (terminated or truncated):
        # Chuẩn hóa quan sát theo thống kê huấn luyện trước khi đưa vào policy.
        normalized_observation = normalization_env.normalize_obs(
            observation.copy()
        )
        action, _ = model.predict(
            normalized_observation,
            deterministic=deterministic,
        )
        observation, reward, terminated, truncated, info = env.step(action)

        episode_return += float(reward)

        e_q = np.asarray(info["e_q"], dtype=np.float64)
        e_dq = np.asarray(info["e_dq"], dtype=np.float64)

        # Cộng dồn |e_q|, e_q², |e_dq| và cập nhật sai số tuyệt đối lớn nhất.
        abs_position_error_sum += np.abs(e_q)
        squared_position_error_sum += e_q ** 2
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
        raise RuntimeError("Evaluation episode ended without any steps.")

    # Tổng hợp chỉ số: trung bình |e|, RMSE = sqrt(mean(e²)), và max |e|.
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
        trace_dir = evaluation_dir / "test_traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = trace_dir / (
            f"pass_{metadata['pass_index']:05d}"
            f"_trial_{metadata['excel_trial']:06d}.csv"
        )
        pd.DataFrame(trace_rows).to_csv(trace_path, index=False)

    env.close()
    return result
