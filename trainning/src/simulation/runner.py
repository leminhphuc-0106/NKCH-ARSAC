"""Chạy mô phỏng một mô hình đã chọn và tính chỉ số bám quỹ đạo."""

import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.config.env_config import DQ_LIMITS, MAX_STEPS, TRAJECTORY_PERIOD
from src.environment import Robot2REnv
from src.simulation.discovery import (
    ACTION_DIM,
    ALGORITHM_CLASSES,
    SpaceOnlyEnv,
    termination_reason,
)

SEED = 42


def fk(q, l1, l2):
    """Động học thuận 2R: từ góc khớp (q1, q2) tính vị trí đầu cuối (x, y).

    x = l1·cos(q1) + l2·cos(q1+q2); y = l1·sin(q1) + l2·sin(q1+q2).
    """
    return (
        l1 * np.cos(q[0]) + l2 * np.cos(q[0] + q[1]),
        l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1]),
    )


def create_simulation_env(record, trajectory_spec=None):
    """Tạo môi trường robot cho simulation.

    Policy sinh trực tiếp mô-men chuẩn hóa (``direct_torque``), nên môi trường
    là ``Robot2REnv`` không cần wrapper hành động. Nếu ``trajectory_spec`` được
    truyền vào, môi trường dùng đúng quỹ đạo, tham số và thời gian đó.
    """
    kwargs = {"reward_config": record.reward_config}
    if trajectory_spec is not None:
        kwargs.update(
            {
                "trajectory_type": trajectory_spec["trajectory_type"],
                "trajectory_options": dict(trajectory_spec["options"]),
                "trajectory_period": float(trajectory_spec["period"]),
                "max_episode_steps": int(trajectory_spec["steps"]),
            }
        )
    return Robot2REnv(**kwargs)


def load_policy_and_normalizer(record):
    """Khôi phục VecNormalize và mô hình SB3 đã huấn luyện."""
    vec = VecNormalize.load(
        str(record.vec_path),
        DummyVecEnv([lambda: SpaceOnlyEnv(record.obs_dim, record.action_dim)]),
    )
    vec.training = False
    vec.norm_reward = False

    algorithm_class = ALGORITHM_CLASSES[record.algorithm]
    model = algorithm_class.load(str(record.model_path), device="cpu")
    return model, vec


def make_initial_row(base_env, l1, l2):
    """Tạo dòng dữ liệu bước 0 trước khi robot thực hiện hành động."""
    q0 = np.asarray(base_env.q, dtype=np.float64)
    dq0 = np.asarray(base_env.dq, dtype=np.float64)
    qref0 = np.asarray(base_env.q_ref, dtype=np.float64)
    x_ref0, y_ref0, _, _, _, _ = (
        base_env.trajectory.get_cartesian_reference(0.0)
    )
    x_act0, y_act0 = fk(q0, l1, l2)
    return {
        "step": 0,
        "time": 0.0,
        "q1_ref": qref0[0], "q2_ref": qref0[1],
        "q1": q0[0], "q2": q0[1],
        "dq1": dq0[0], "dq2": dq0[1],
        "e_q1": 0.0, "e_q2": 0.0,
        "tau1": 0.0, "tau2": 0.0,
        "tau_command1": 0.0, "tau_command2": 0.0,
        "tau_requested1": 0.0, "tau_requested2": 0.0,
        "velocity_safety_intervened": False,
        "velocity_safety_feasible": True,
        "ee_ref_x_cm": float(x_ref0 * 100.0),
        "ee_ref_y_cm": float(y_ref0 * 100.0),
        "ee_act_x_cm": float(x_act0 * 100.0),
        "ee_act_y_cm": float(y_act0 * 100.0),
        "ee_error_m": float(np.hypot(x_act0 - x_ref0, y_act0 - y_ref0)),
        "reward": 0.0,
        "terminated": False,
        "truncated": False,
        "position_violation": False,
        "velocity_violation": False,
    }


def make_step_row(step, info, l1, l2, terminated, truncated):
    """Chuyển ``info`` của một bước môi trường thành hàng bảng dữ liệu."""
    q = np.asarray(info["q"], dtype=np.float64)
    dq = np.asarray(info["dq"], dtype=np.float64)
    tau = np.asarray(info["tau"], dtype=np.float64)
    tau_command = np.asarray(info["tau_command"], dtype=np.float64)
    tau_requested = np.asarray(
        info["tau_command_requested"], dtype=np.float64
    )
    x_ref = float(info["x_ref"])
    y_ref = float(info["y_ref"])
    x_act, y_act = fk(q, l1, l2)

    return {
        "step": int(step),
        "time": float(info["time"]),
        "q1_ref": float(info["q_ref"][0]),
        "q2_ref": float(info["q_ref"][1]),
        "q1": float(q[0]), "q2": float(q[1]),
        "dq1": float(dq[0]), "dq2": float(dq[1]),
        "e_q1": float(info["e_q"][0]),
        "e_q2": float(info["e_q"][1]),
        "tau1": float(tau[0]), "tau2": float(tau[1]),
        "tau_command1": float(tau_command[0]),
        "tau_command2": float(tau_command[1]),
        "tau_requested1": float(tau_requested[0]),
        "tau_requested2": float(tau_requested[1]),
        "velocity_safety_intervened": bool(
            info["velocity_safety_intervened"]
        ),
        "velocity_safety_feasible": bool(
            info["velocity_safety_feasible"]
        ),
        "ee_ref_x_cm": x_ref * 100.0,
        "ee_ref_y_cm": y_ref * 100.0,
        "ee_act_x_cm": x_act * 100.0,
        "ee_act_y_cm": y_act * 100.0,
        "ee_error_m": float(np.hypot(x_act - x_ref, y_act - y_ref)),
        "reward": float(info.get("reward", 0.0)),
        "position_cost": float(info.get("position_cost", np.nan)),
        "velocity_cost": float(info.get("velocity_cost", np.nan)),
        "acceleration_cost": float(info.get("acceleration_cost", np.nan)),
        "torque_cost": float(info.get("torque_cost", np.nan)),
        "torque_smoothness_cost": float(
            info.get("torque_smoothness_cost", np.nan)
        ),
        "velocity_margin_cost": float(
            info.get("velocity_margin_cost", np.nan)
        ),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "position_violation": bool(info["position_violation"]),
        "velocity_violation": bool(info["velocity_violation"]),
    }


def summarize_dataframe(
    record,
    df,
    info,
    terminated,
    truncated,
    steps,
    max_episode_steps=MAX_STEPS,
    trajectory_spec=None,
):
    """Tính các chỉ số tổng hợp bám quỹ đạo từ bảng dữ liệu từng bước."""
    e_q = np.asarray(df[["e_q1", "e_q2"]], dtype=np.float64)
    tau = np.asarray(df[["tau1", "tau2"]], dtype=np.float64)
    ee = np.asarray(df["ee_error_m"], dtype=np.float64)
    dq_ratio = (
        np.abs(np.asarray(df[["dq1", "dq2"]], dtype=np.float64))
        / DQ_LIMITS
    )

    summary = {
        "algorithm": record.algorithm,
        "steps": int(steps),
        # Hoàn thành trọn vẹn khi bị cắt do hết thời gian và đủ số bước.
        "complete": bool(truncated and steps >= int(max_episode_steps)),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "termination_reason": termination_reason(info, terminated, truncated),
        "position_violation": bool(info.get("position_violation", False)),
        "velocity_violation": bool(info.get("velocity_violation", False)),
        "velocity_safety_interventions": int(
            df["velocity_safety_intervened"].sum()
        ),
        "velocity_safety_infeasible_steps": int(
            (~df["velocity_safety_feasible"]).sum()
        ),
        "return": float(df["reward"].sum()),
        # RMSE = sqrt(mean(e²)) cho từng khớp.
        "rmse_q1": float(np.sqrt(np.mean(e_q[:, 0] ** 2))),
        "rmse_q2": float(np.sqrt(np.mean(e_q[:, 1] ** 2))),
        "mean_abs_error_q1": float(np.mean(np.abs(e_q[:, 0]))),
        "mean_abs_error_q2": float(np.mean(np.abs(e_q[:, 1]))),
        "max_abs_error_q1": float(np.max(np.abs(e_q[:, 0]))),
        "max_abs_error_q2": float(np.max(np.abs(e_q[:, 1]))),
        # Sai số đầu cuối Cartesian (m).
        "rmse_ee_m": float(np.sqrt(np.mean(ee ** 2))),
        "max_ee_error_m": float(np.max(ee)),
        "max_dq_ratio_q1": float(np.max(dq_ratio[:, 0])),
        "max_dq_ratio_q2": float(np.max(dq_ratio[:, 1])),
        "mean_abs_tau1": float(np.mean(np.abs(tau[:, 0]))),
        "mean_abs_tau2": float(np.mean(np.abs(tau[:, 1]))),
        "max_abs_tau1": float(np.max(np.abs(tau[:, 0]))),
        "max_abs_tau2": float(np.max(np.abs(tau[:, 1]))),
        # Giá trị trung bình từng thành phần chi phí reward (nếu có trong df).
        "mean_reward_terms": {
            key: float(df[key].mean())
            for key in (
                "position_cost",
                "velocity_cost",
                "acceleration_cost",
                "torque_cost",
                "torque_smoothness_cost",
                "velocity_margin_cost",
            )
            if key in df
        },
    }
    if trajectory_spec is not None:
        summary["trajectory_type"] = trajectory_spec["trajectory_type"]
        summary["trajectory_period_s"] = float(trajectory_spec["period"])
        summary["trajectory_duration_s"] = float(trajectory_spec["duration"])
        summary["trajectory_steps"] = int(trajectory_spec["steps"])
        summary["trajectory_options"] = {
            key: float(value)
            for key, value in trajectory_spec["options"].items()
        }
    return summary


def run_simulation(record, trajectory_spec=None, seed=SEED):
    """Chạy một episode mô phỏng tất định với mô hình đã chọn.

    Dựng môi trường robot, khôi phục VecNormalize, nạp mô hình, chạy đến khi
    kết thúc và ghi lại từng bước. Trả về ``(df, summary)`` với dữ liệu theo
    bước và các chỉ số tổng hợp.
    """
    env = create_simulation_env(record, trajectory_spec=trajectory_spec)
    model, vec = load_policy_and_normalizer(record)

    obs, _ = env.reset(seed=seed)
    l1 = float(env.parameter_set["l1"])
    l2 = float(env.parameter_set["l2"])
    max_episode_steps = int(
        getattr(env, "max_episode_steps", MAX_STEPS)
    )

    # Ghi lại trạng thái ban đầu (bước 0) trước khi vào vòng lặp.
    rows = [make_initial_row(env, l1, l2)]

    terminated = truncated = False
    steps = 0
    info = {}

    while not (terminated or truncated):
        # Chuẩn hóa quan sát rồi lấy hành động tất định từ policy.
        normalized_obs = vec.normalize_obs(obs.copy())
        action, _ = model.predict(normalized_obs, deterministic=True)
        action = np.clip(
            np.asarray(action, dtype=np.float64).reshape(ACTION_DIM),
            -1.0,
            1.0,
        )
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1

        row = make_step_row(steps, info, l1, l2, terminated, truncated)
        row["reward"] = float(reward)
        rows.append(row)

    env.close()
    df = pd.DataFrame(rows)
    summary = summarize_dataframe(
        record=record,
        df=df,
        info=info,
        terminated=terminated,
        truncated=truncated,
        steps=steps,
        max_episode_steps=max_episode_steps,
        trajectory_spec=trajectory_spec,
    )
    return df, summary


def build_reference(record, trajectory_spec=None):
    """Sinh mẫu quỹ đạo tham chiếu Descartes để vẽ (đơn vị cm).

    Returns:
        tuple: ``(times, x_cm, y_cm)`` với 1001 điểm trên một chu kỳ.
    """
    env = create_simulation_env(record, trajectory_spec=trajectory_spec)
    env.reset(seed=SEED)
    if trajectory_spec is not None:
        period = float(trajectory_spec["duration"])
    else:
        period = float(TRAJECTORY_PERIOD)
    times = np.linspace(0.0, period, 1001)
    x, y = [], []
    for t in times:
        xr, yr, _, _, _, _ = env.trajectory.get_cartesian_reference(t)
        x.append(xr * 100.0)
        y.append(yr * 100.0)
    env.close()
    return times, np.asarray(x), np.asarray(y)
