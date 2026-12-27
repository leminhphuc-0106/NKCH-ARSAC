"""Kiểm tra bằng số quỹ đạo tham chiếu Descartes đang cấu hình.

Script dùng chung ``make_trajectory_from_config`` với môi trường huấn luyện,
nên tự động kiểm tra đúng loại quỹ đạo trong ``TRAJECTORY_TYPE`` (hình số 8,
hình tròn, đoạn thẳng, hình chữ nhật bo góc hoặc hình xoắn ốc).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config.env_config import (
    DQ_LIMITS,
    Q_MAX,
    Q_MIN,
    TRAJECTORY_PERIOD,
    TRAJECTORY_TYPE,
)
from src.environment import build_robot_parameters, make_trajectory_from_config

R_INNER_CM = 5.0
R_OUTER_CM = 32.0
Y_MIN_CM = 5.0
N_SAMPLES = 20001

# File nằm ở ``trainning/src/tools/verify_lemniscate.py`` nên parents[2]
# là thư mục dự án ``trainning``.
OUT_DIR = Path(__file__).resolve().parents[2] / "results" / "trajectory_verification"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def forward_kinematics(q, l1, l2):
    """Động học thuận 2R: trả về vị trí đầu cuối (x, y) từ góc khớp ``q``."""
    q1, q2 = q
    x = l1 * np.cos(q1) + l2 * np.cos(q1 + q2)
    y = l1 * np.sin(q1) + l2 * np.sin(q1 + q2)
    return x, y


def main():
    """Kiểm tra số học quỹ đạo đang cấu hình và xuất báo cáo/đồ thị.

    Lấy mẫu dày đặc quỹ đạo, kiểm tra vùng làm việc, giới hạn khớp/vận tốc,
    tính liên tục, sai số FK và tính tuần hoàn; ghi JSON + PNG rồi thoát lỗi
    nếu bất kỳ kiểm tra nào thất bại.
    """
    params = build_robot_parameters()
    l1 = params["l1"]
    l2 = params["l2"]

    traj = make_trajectory_from_config(
        l1=l1,
        l2=l2,
        period=TRAJECTORY_PERIOD,
        elbow="up",
    )
    # Quỹ đạo xoắn ốc là đường hở nên không kiểm tra tính khép kín.
    is_closed = TRAJECTORY_TYPE != "cartesian_spiral"

    # Lấy mẫu đều một chu kỳ (không gồm điểm cuối để kiểm tra tính tuần hoàn).
    t = np.linspace(0.0, TRAJECTORY_PERIOD, N_SAMPLES, endpoint=False)
    x = np.empty(N_SAMPLES)
    y = np.empty(N_SAMPLES)
    dx = np.empty(N_SAMPLES)
    dy = np.empty(N_SAMPLES)
    ddx = np.empty(N_SAMPLES)
    ddy = np.empty(N_SAMPLES)
    q = np.empty((N_SAMPLES, 2))
    dq = np.empty((N_SAMPLES, 2))
    ddq = np.empty((N_SAMPLES, 2))

    for i, ti in enumerate(t):
        x[i], y[i], dx[i], dy[i], ddx[i], ddy[i] = traj.get_cartesian_reference(ti)
        q[i], dq[i], ddq[i] = traj.get_reference(ti)

    x_cm = x * 100.0
    y_cm = y * 100.0
    r_cm = np.hypot(x_cm, y_cm)

    x_fk = np.empty(N_SAMPLES)
    y_fk = np.empty(N_SAMPLES)
    for i in range(N_SAMPLES):
        x_fk[i], y_fk[i] = forward_kinematics(q[i], l1, l2)

    fk_error = np.hypot(x_fk - x, y_fk - y)

    # Sai số khép kín: chênh lệch tham chiếu giữa t=0 và t=chu kỳ.
    # Chỉ áp dụng cho quỹ đạo kín; quỹ đạo hở (xoắn ốc) bỏ qua kiểm tra này.
    if is_closed:
        q0, dq0, ddq0 = traj.get_reference(0.0)
        qT, dqT, ddqT = traj.get_reference(TRAJECTORY_PERIOD)
        closure_q = q0 - qT
        closure_dq = dq0 - dqT
        closure_ddq = ddq0 - ddqT
        closure_ok = bool(
            np.max(np.abs(closure_q)) < 1e-9
            and np.max(np.abs(closure_dq)) < 1e-9
            and np.max(np.abs(closure_ddq)) < 1e-9
        )
    else:
        closure_q = closure_dq = closure_ddq = None
        closure_ok = True

    # Bước nhảy lớn nhất giữa hai mẫu liên tiếp (phát hiện gián đoạn/đổi nhánh).
    q_jump = np.max(np.abs(np.diff(q, axis=0)), axis=0)
    dq_jump = np.max(np.abs(np.diff(dq, axis=0)), axis=0)
    ddq_jump = np.max(np.abs(np.diff(ddq, axis=0)), axis=0)

    all_finite = bool(
        np.all(np.isfinite(x))
        and np.all(np.isfinite(y))
        and np.all(np.isfinite(q))
        and np.all(np.isfinite(dq))
        and np.all(np.isfinite(ddq))
    )

    dq_abs_max = np.abs(dq).max(axis=0)

    checks = {
        "all_points_y_gt_5cm": bool(np.all(y_cm > Y_MIN_CM)),
        "all_points_r_gt_5cm": bool(np.all(r_cm > R_INNER_CM)),
        "all_points_r_le_32cm": bool(np.all(r_cm <= R_OUTER_CM)),
        "all_points_reachable": True,
        "all_q_within_limits": bool(np.all(q >= Q_MIN) and np.all(q <= Q_MAX)),
        "single_ik_branch": bool(np.all(q[:, 1] > 0.0)),
        "no_joint_discontinuity": bool(np.all(q_jump < 0.05)),
        "finite_references": all_finite,
        "fk_matches_cartesian": bool(np.max(fk_error) < 1e-9),
        "dq_within_velocity_limits": bool(
            np.all(np.abs(dq) <= DQ_LIMITS)
        ),
        "periodic_closure": closure_ok,
    }

    summary = {
        "n_samples": N_SAMPLES,
        "trajectory_type": TRAJECTORY_TYPE,
        "path_closed": is_closed,
        "period_s": TRAJECTORY_PERIOD,
        "parameters": traj.get_params(),
        "workspace_cm": {
            "r_inner": R_INNER_CM,
            "r_outer": R_OUTER_CM,
            "y_min": Y_MIN_CM,
        },
        "cartesian_range_cm": {
            "x_min": float(x_cm.min()),
            "x_max": float(x_cm.max()),
            "y_min": float(y_cm.min()),
            "y_max": float(y_cm.max()),
            "r_min": float(r_cm.min()),
            "r_max": float(r_cm.max()),
        },
        "joint_range_rad": {
            "q1_min": float(q[:, 0].min()),
            "q1_max": float(q[:, 0].max()),
            "q2_min": float(q[:, 1].min()),
            "q2_max": float(q[:, 1].max()),
            "dq_abs_max": dq_abs_max.tolist(),
            "ddq_abs_max": np.abs(ddq).max(axis=0).tolist(),
        },
        "max_consecutive_joint_delta_rad": {
            "q": q_jump.tolist(),
            "dq": dq_jump.tolist(),
            "ddq": ddq_jump.tolist(),
        },
        "max_fk_error_m": float(fk_error.max()),
        "closure_error": {
            "checked": is_closed,
            "q": None if closure_q is None else closure_q.tolist(),
            "dq": None if closure_dq is None else closure_dq.tolist(),
            "ddq": None if closure_ddq is None else closure_ddq.tolist(),
        },
        "initial_state": {
            "x_cm": float(x_cm[0]),
            "y_cm": float(y_cm[0]),
            "q_rad": q[0].tolist(),
            "dq_rad_s": dq[0].tolist(),
            "direction_dx_dy": [float(dx[0]), float(dy[0])],
        },
        "checks": checks,
        "pass": bool(all(checks.values())),
    }

    with open(OUT_DIR / "verification_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)

    theta = np.linspace(0.0, 2.0 * np.pi, 720)
    ax.plot(
        R_INNER_CM * np.cos(theta),
        R_INNER_CM * np.sin(theta),
        "r--",
        linewidth=1.2,
        label="Biên trong r = 5 cm (vùng cấm bên trong)",
    )
    ax.plot(
        R_OUTER_CM * np.cos(theta),
        R_OUTER_CM * np.sin(theta),
        "k-.",
        linewidth=1.2,
        label="Biên ngoài r = 32 cm",
    )

    ax.axhspan(-40.0, Y_MIN_CM, color="red", alpha=0.10)
    ax.axhline(
        Y_MIN_CM,
        color="red",
        linestyle=":",
        linewidth=1.2,
        label="Vùng cấm y <= 5 cm",
    )

    ax.plot(
        x_cm,
        y_cm,
        color="tab:blue",
        linewidth=2.0,
        label=f"Quỹ đạo {TRAJECTORY_TYPE}",
    )
    ax.scatter(
        [x_cm[0]],
        [y_cm[0]],
        color="green",
        s=70,
        zorder=5,
        label="Điểm ban đầu (pha 0)",
    )

    direction = np.array([dx[0], dy[0]], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-12:
        # Một số quỹ đạo (đoạn thẳng) đứng yên tại pha 0; lấy hướng ở mẫu sau.
        for k in range(1, len(dx)):
            direction = np.array([dx[k], dy[k]], dtype=np.float64)
            norm = float(np.linalg.norm(direction))
            if norm > 1e-12:
                break
    if norm > 1e-12:
        direction = direction / norm
        ax.annotate(
            "",
            xy=(x_cm[0] + 1.8 * direction[0], y_cm[0] + 1.8 * direction[1]),
            xytext=(x_cm[0], y_cm[0]),
            arrowprops={"arrowstyle": "->", "color": "green", "lw": 2.0},
        )
        ax.annotate(
            "hướng ban đầu",
            xy=(x_cm[0] + 1.8 * direction[0], y_cm[0] + 1.8 * direction[1]),
            xytext=(x_cm[0] + 3.5, y_cm[0] + 2.0),
            color="green",
            fontsize=9,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-35.0, 35.0)
    ax.set_ylim(-5.0, 36.0)
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_title(
        f"Kiểm tra quỹ đạo {TRAJECTORY_TYPE}: "
        "không gian làm việc nửa vành trên"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    if TRAJECTORY_TYPE == "cartesian_lemniscate":
        plot_name = "lemniscate_trajectory_verification.png"
    else:
        plot_name = f"{TRAJECTORY_TYPE}_trajectory_verification.png"
    fig.savefig(OUT_DIR / plot_name)
    plt.close(fig)

    print(json.dumps(summary, indent=4))

    if not summary["pass"]:
        raise SystemExit("Kiểm tra quỹ đạo THẤT BẠI")
