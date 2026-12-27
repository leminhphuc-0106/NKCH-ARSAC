"""Simulation tương tác: chạy một quỹ đạo rồi trả về terminal."""

import numpy as np
import pandas as pd

from src.config.env_config import DT, MAX_STEPS, TRAJECTORY_PERIOD
from src.simulation.runner import (
    ACTION_DIM,
    SEED,
    create_simulation_env,
    load_policy_and_normalizer,
    make_initial_row,
    make_step_row,
    summarize_dataframe,
)


def run_interactive_simulation(record, trajectory_spec=None, seed=SEED):
    """Chạy và hiển thị simulation đúng một episode rồi đóng cửa sổ.

    Cửa sổ tự đóng khi episode kết thúc (hết thời gian quỹ đạo hoặc vi phạm
    giới hạn), hoặc sớm hơn nếu người dùng nhấn ``q`` trên cửa sổ đồ thị.
    Dữ liệu episode được trả về để lưu.

    Returns:
        tuple: ``(df, summary, ref_x_cm, ref_y_cm)``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    env = create_simulation_env(record, trajectory_spec=trajectory_spec)
    model, vec = load_policy_and_normalizer(record)

    obs, _ = env.reset(seed=seed)
    l1 = float(env.parameter_set["l1"])
    l2 = float(env.parameter_set["l2"])

    # Sinh đường tham chiếu để vẽ trên vùng làm việc.
    if trajectory_spec is not None:
        ref_period = float(trajectory_spec["duration"])
    else:
        ref_period = float(TRAJECTORY_PERIOD)
    ref_times = np.linspace(0.0, ref_period, 1001)
    ref_x_list, ref_y_list = [], []
    for t in ref_times:
        xr, yr, _, _, _, _ = env.trajectory.get_cartesian_reference(
            float(t)
        )
        ref_x_list.append(xr * 100.0)
        ref_y_list.append(yr * 100.0)
    ref_x = np.asarray(ref_x_list)
    ref_y = np.asarray(ref_y_list)

    fig, ax = plt.subplots(figsize=(9, 8), dpi=100)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-35, 35)
    ax.set_ylim(-5, 36)
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    mode = "Adaptive" if record.adaptive_reward else "Non-Adaptive"
    ax.set_title(f"2R robot — {record.name} [{mode}]")
    ax.grid(True, alpha=0.3)
    ax.plot(ref_x, ref_y, "k--", lw=1.2, label="reference")
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(5 * np.cos(theta), 5 * np.sin(theta), "r:", lw=0.8)
    ax.plot(32 * np.cos(theta), 32 * np.sin(theta), "k:", lw=0.8)
    ax.axhline(5, color="red", ls=":", lw=0.8)
    ax.legend(loc="upper right", fontsize=8)
    ax.text(
        0.02,
        0.04,
        "Nhấn 'q' trên cửa sổ đồ thị để kết thúc",
        transform=ax.transAxes,
        fontsize=9,
        color="tab:blue",
    )

    link1, = ax.plot([], [], "o-", color="tab:blue", lw=4, ms=7)
    link2, = ax.plot([], [], "o-", color="tab:cyan", lw=4, ms=7)
    ee, = ax.plot([], [], "o", color="tab:red", ms=9, zorder=6)
    trail, = ax.plot([], [], color="tab:red", lw=1.4, alpha=0.7)
    info_text = ax.text(
        0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=10
    )

    state = {
        "running": True,
        "obs": obs,
        "rows": [make_initial_row(env, l1, l2)],
        "steps": 0,
        "terminated": False,
        "truncated": False,
        "info": {},
        "episode": 1,
        "max_episode_steps": int(
            getattr(env, "max_episode_steps", MAX_STEPS)
        ),
    }

    def on_key(event):
        """Đóng simulation khi người dùng nhấn phím q."""
        if event.key is not None and event.key.lower() == "q":
            state["running"] = False
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(frame):
        """Thực hiện một bước mô phỏng và cập nhật hình vẽ."""
        if not state["running"]:
            return link1, link2, ee, trail, info_text

        normalized_obs = vec.normalize_obs(np.asarray(state["obs"]).copy())
        action, _ = model.predict(normalized_obs, deterministic=True)
        action = np.clip(
            np.asarray(action, dtype=np.float64).reshape(ACTION_DIM),
            -1.0,
            1.0,
        )
        obs, reward, terminated, truncated, info = env.step(action)
        state["obs"] = obs
        state["steps"] += 1
        state["terminated"] = bool(terminated)
        state["truncated"] = bool(truncated)
        state["info"] = info

        row = make_step_row(
            state["steps"], info, l1, l2, terminated, truncated
        )
        row["reward"] = float(reward)
        state["rows"].append(row)

        q1 = float(row["q1"])
        q2 = float(row["q2"])
        x1 = l1 * 100.0 * np.cos(q1)
        y1 = l1 * 100.0 * np.sin(q1)
        x2 = x1 + l2 * 100.0 * np.cos(q1 + q2)
        y2 = y1 + l2 * 100.0 * np.sin(q1 + q2)
        link1.set_data([0, x1], [0, y1])
        link2.set_data([x1, x2], [y1, y2])
        ee.set_data([x2], [y2])
        rows = state["rows"]
        trail.set_data(
            [item["ee_act_x_cm"] for item in rows],
            [item["ee_act_y_cm"] for item in rows],
        )
        info_text.set_text(
            f"Episode={state['episode']} | t={row['time']:.2f} s | "
            f"step={int(row['step'])}/{state['max_episode_steps']}\n"
            f"|e_ee|={row['ee_error_m'] * 1000:.2f} mm  "
            f"e_q1={row['e_q1']:.4f}  e_q2={row['e_q2']:.4f}"
        )
        if state["terminated"] or state["truncated"]:
            state["running"] = False
            try:
                anim.event_source.stop()
            except Exception:
                pass
            plt.close(fig)
        return link1, link2, ee, trail, info_text

    interval = max(20, int(DT * 1000.0))
    anim = FuncAnimation(
        fig,
        update,
        interval=interval,
        repeat=True,
        blit=False,
        cache_frame_data=False,
    )
    plt.show()
    try:
        anim.event_source.stop()
    except Exception:
        pass
    plt.close(fig)

    df = pd.DataFrame(state["rows"])
    summary = summarize_dataframe(
        record=record,
        df=df,
        info=state["info"],
        terminated=state["terminated"],
        truncated=state["truncated"],
        steps=state["steps"],
        max_episode_steps=state["max_episode_steps"],
        trajectory_spec=trajectory_spec,
    )
    env.close()
    return df, summary, ref_x, ref_y
