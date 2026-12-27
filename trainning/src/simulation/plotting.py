"""Lưu dữ liệu/đồ thị mô phỏng và hiển thị animation robot 2R."""

import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def save_outputs(
    record, df, summary, ref_x, ref_y, out, trajectory_spec=None
):
    """Lưu dữ liệu, đồ thị và file tổng kết của một lần mô phỏng.

    Ghi CSV dữ liệu từng bước cùng các hình: vị trí khớp, sai lệch bám, mô-men,
    quỹ đạo đầu cuối; sau đó ghi ``simulation_summary.json`` vào ``out``.
    """
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "simulation_data.csv", index=False)

    # Đồ thị vị trí khớp thực (nét liền) so với tham chiếu (nét đứt).
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=150, sharex=True)
    for ax, j in zip(axes, ("1", "2")):
        ax.plot(df["time"], df[f"q{j}_ref"], "k--", lw=1.2, label="reference")
        ax.plot(
            df["time"],
            df[f"q{j}"],
            color="tab:red",
            lw=1.5,
            label=record.algorithm,
        )
        ax.set_ylabel(f"q{j} [rad]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title(f"Vị trí khớp: {record.name}")
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(out / "joint_positions.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=150, sharex=True)
    for ax, j in zip(axes, ("1", "2")):
        ax.plot(
            df["time"],
            df[f"e_q{j}"],
            color="tab:red",
            lw=1.5,
            label=record.algorithm,
        )
        ax.set_ylabel(f"e_q{j} [rad]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title(f"Sai lệch bám khớp: {record.name}")
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(out / "joint_errors.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=150, sharex=True)
    for ax, j in zip(axes, ("1", "2")):
        ax.plot(df["time"], df[f"tau_command{j}"], color="tab:blue",
                lw=1.2, alpha=0.7, label="commanded")
        ax.plot(df["time"], df[f"tau{j}"], color="tab:red",
                lw=1.6, label="applied")
        ax.set_ylabel(f"tau{j} [N·m]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title(f"Mô-men: {record.name}")
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(out / "torques.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
    ax.plot(ref_x, ref_y, "k--", lw=1.4, label="reference")
    ax.plot(
        df["ee_act_x_cm"],
        df["ee_act_y_cm"],
        color="tab:red",
        lw=1.7,
        label=record.algorithm,
    )
    ax.scatter([ref_x[0]], [ref_y[0]], color="black", s=50, zorder=5,
               label="start")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_title(f"Quỹ đạo đầu cuối: {record.name}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "workspace.png")
    plt.close(fig)

    payload = {
        "selected_model": str(record.model_path),
        "selected_vecnormalize": str(record.vec_path),
        "model_name": record.name,
        "model_kind": record.kind,
        "training_mode": (
            "adaptive" if record.adaptive_reward else "non_adaptive"
        ),
        "checkpoint_timesteps": record.steps,
        "algorithm": record.algorithm,
        "observation_dim": record.obs_dim,
        "action_dim": record.action_dim,
        "reward_config": record.reward_config.name,
        "trajectory_spec": trajectory_spec,
        "simulation": summary,
    }
    (out / "simulation_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def show_animation(record, df, ref_x, ref_y):
    """Hiển thị animation robot 2R bám quỹ đạo cho một episode đã chạy.

    Vẽ thanh nối, đầu cuối, vệt di chuyển và thông tin sai số theo thời gian.
    """
    fig, ax = plt.subplots(figsize=(9, 8), dpi=100)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-35, 35)
    ax.set_ylim(-5, 36)
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_title(f"2R robot — {record.name}")
    ax.grid(True, alpha=0.3)
    ax.plot(ref_x, ref_y, "k--", lw=1.2, label="reference")
    # Vẽ các biên vùng làm việc: vòng trong r=5cm và vòng ngoài r=32cm.
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(5 * np.cos(theta), 5 * np.sin(theta), "r:", lw=0.8)
    ax.plot(32 * np.cos(theta), 32 * np.sin(theta), "k:", lw=0.8)
    ax.axhline(5, color="red", ls=":", lw=0.8)
    ax.legend(loc="upper right", fontsize=8)

    link1, = ax.plot([], [], "o-", color="tab:blue", lw=4, ms=7)
    link2, = ax.plot([], [], "o-", color="tab:cyan", lw=4, ms=7)
    ee, = ax.plot([], [], "o", color="tab:red", ms=9, zorder=6)
    trail, = ax.plot([], [], color="tab:red", lw=1.4, alpha=0.7)
    info_text = ax.text(0.02, 0.96, "", transform=ax.transAxes,
                        va="top", fontsize=10)

    def update(frame):
        """Cập nhật hình vẽ cho khung hình thứ ``frame``."""
        row = df.iloc[frame]
        q1 = float(row["q1"])
        q2 = float(row["q2"])
        # Động học thuận với chiều dài khâu l1=20cm, l2=15cm (hiển thị theo cm).
        x1 = 20 * np.cos(q1)
        y1 = 20 * np.sin(q1)
        x2 = x1 + 15 * np.cos(q1 + q2)
        y2 = y1 + 15 * np.sin(q1 + q2)
        link1.set_data([0, x1], [0, y1])
        link2.set_data([x1, x2], [y1, y2])
        ee.set_data([x2], [y2])
        trail.set_data(
            df["ee_act_x_cm"].iloc[: frame + 1],
            df["ee_act_y_cm"].iloc[: frame + 1],
        )
        info_text.set_text(
            f"t={row['time']:.2f} s | step={int(row['step'])}\n"
            f"|e_ee|={row['ee_error_m'] * 1000:.2f} mm  "
            f"e_q1={row['e_q1']:.4f}  e_q2={row['e_q2']:.4f}"
        )
        return link1, link2, ee, trail, info_text

    interval = max(20, int(record_dt_ms(df, 50)))
    anim = FuncAnimation(
        fig, update, frames=len(df), interval=interval,
        repeat=False, blit=False,
    )
    plt.show()
    return anim


def record_dt_ms(df, default):
    """Ước lượng khoảng thời gian giữa hai khung (ms) để chạy animation.

    Lấy hiệu thời gian ``time`` giữa hai dòng đầu; nếu không có thì dùng ``default``.
    """
    if "time" in df and len(df) > 1:
        dt = float(df["time"].iloc[1] - df["time"].iloc[0])
        if dt > 0:
            return dt * 1000.0
    return default


def print_summary(summary):
    """In gọn các chỉ số chính của một lần mô phỏng ra terminal."""
    print("\n" + "=" * 60)
    print("KẾT QUẢ MÔ PHỎNG")
    print("=" * 60)
    print(f"Số bước         : {summary['steps']}")
    if "trajectory_type" in summary:
        print(f"Quỹ đạo         : {summary['trajectory_type']}")
        print(
            f"Thời gian T     : {summary['trajectory_period_s']:.2f} s"
        )
    print(f"Hoàn thành      : {summary['complete']}")
    print(f"Lý do kết thúc  : {summary['termination_reason']}")
    print(f"Điểm thưởng     : {summary['return']:.6f}")
    print(f"RMSE q1 / q2    : {summary['rmse_q1']:.6f} / {summary['rmse_q2']:.6f}")
    print(f"Max |e_q1|/|e_q2|: "
          f"{summary['max_abs_error_q1']:.6f} / {summary['max_abs_error_q2']:.6f}")
    print(f"EE RMSE / max   : {summary['rmse_ee_m']:.6f} m / "
          f"{summary['max_ee_error_m']:.6f} m")
    print(f"Tỉ số dq cực đại: q1={summary['max_dq_ratio_q1']:.4f} "
          f"q2={summary['max_dq_ratio_q2']:.4f}")
    print("=" * 60 + "\n")
