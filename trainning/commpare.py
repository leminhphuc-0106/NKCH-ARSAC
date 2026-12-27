
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# 1. LOAD DATA
# =========================

SIMULATIONS_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "simulations"
)

TRAJECTORY_LABELS = {
    "circle": "Circle",
    "lemniscate": "Lemniscate (figure eight)",
    "line": "Straight line",
    "rounded_rectangle": "Rounded rectangle",
    "spiral": "Spiral",
}

trajectory_dirs = sorted(
    [p for p in SIMULATIONS_DIR.iterdir() if p.is_dir()],
    key=lambda p: p.name
)

if not trajectory_dirs:
    raise FileNotFoundError(
        f"No trajectory result folders found in {SIMULATIONS_DIR}"
    )

ALL_OPTION = len(trajectory_dirs) + 1

print("Select trajectory to compare:")
for index, folder in enumerate(trajectory_dirs, start=1):
    label = TRAJECTORY_LABELS.get(folder.name, folder.name)
    print(f"  {index}. {label} ({folder.name})")
print(f"  {ALL_OPTION}. All trajectories")

while True:
    selection = input(
        f"Enter selection (1-{len(trajectory_dirs)} or {ALL_OPTION} for all): "
    ).strip()
    try:
        selected_index = int(selection)
    except ValueError:
        print("Enter a number from the list.")
        continue

    if 1 <= selected_index <= len(trajectory_dirs):
        selected_dirs = [trajectory_dirs[selected_index - 1]]
        break

    if selected_index == ALL_OPTION:
        selected_dirs = list(trajectory_dirs)
        break

    print(
        f"Selection must be between 1 and {len(trajectory_dirs)}, "
        f"or {ALL_OPTION} for all."
    )


def load_datasets(base_dir):

    run_dirs = sorted(
        [p for p in base_dir.iterdir() if p.is_dir()],
        key=lambda p: p.name
    )

    if len(run_dirs) < 2:
        print(
            f"Warning: expected at least 2 simulation folders in {base_dir}, "
            f"found {len(run_dirs)}, skipping"
        )
        return {}

    datasets = {}

    for folder in run_dirs:
        csv_path = folder / "simulation_data.csv"

        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        algorithm = folder.name.split("_run_")[0]
        alpha_match = re.search(
            r"_adap(?:_alpha)?([0-9]*\.?[0-9]+)(?:_|$)", folder.name
        )
        if alpha_match:
            name = f"{algorithm} adap a={alpha_match.group(1)}"
        elif "_adap_" in folder.name or folder.name.endswith("_adap"):
            name = f"{algorithm} adap"
        else:
            name = f"{algorithm} base"
        if name in datasets:
            name = f"{name} {folder.name[-15:]}"
        datasets[name] = pd.read_csv(csv_path)

    return datasets


# =========================
# 2. CALCULATE METRICS
# =========================

def calculate_metrics(df):

    # End-effector tracking error (m -> mm)
    ee_error = df["ee_error_m"].dropna().to_numpy() * 1000

    # Joint errors (rad -> degree)
    joint_errors = np.concatenate([
        df["e_q1"].dropna().to_numpy(),
        df["e_q2"].dropna().to_numpy()
    ])

    joint_errors = np.abs(np.degrees(joint_errors))

    # Torque
    torque = df[["tau1", "tau2"]].dropna().to_numpy()

    # Safety
    interventions = df[
        "velocity_safety_intervened"
    ].fillna(False).astype(bool).sum()

    violations = (
        df["position_violation"].fillna(False).astype(bool).sum()
        + df["velocity_violation"].fillna(False).astype(bool).sum()
    )

    return {
        "EE RMSE (mm)": np.sqrt(np.mean(ee_error ** 2)),
        "EE Max Error (mm)": np.max(ee_error),
        "Joint MAE (deg)": np.mean(joint_errors),
        "Average Reward": df["reward"].mean(),
        "Total Reward": df["reward"].sum(),
        "Torque RMS": np.sqrt(np.mean(torque ** 2)),
        "Safety Interventions": interventions,
        "Violations": violations
    }


# =========================
# 3. COMPARE AND PLOT
# =========================

metrics = [
    "EE RMSE (mm)",
    "EE Max Error (mm)",
    "Joint MAE (deg)",
    "Average Reward",
    "Total Reward",
    "Torque RMS",
    "Safety Interventions",
    "Violations"
]


def compare_trajectory(base_dir):

    datasets = load_datasets(base_dir)

    if not datasets:
        return

    results = pd.DataFrame({
        name: calculate_metrics(df)
        for name, df in datasets.items()
    }).T

    label = TRAJECTORY_LABELS.get(base_dir.name, base_dir.name)

    print(f"\n========== {label.upper()}: COMPARISON RESULTS ==========")
    print(results.round(4).to_string())

    num_runs = len(results)
    cmap = plt.get_cmap("tab10" if num_runs <= 10 else "tab20")
    bar_colors = [cmap(i % cmap.N) for i in range(num_runs)]

    for metric in metrics:

        fig, ax = plt.subplots(figsize=(8, 5))

        values = results[metric]

        bars = ax.bar(
            values.index,
            values.values,
            width=0.5,
            color=bar_colors,
            edgecolor="black",
            linewidth=0.6
        )

        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_ylabel("Value")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        ax.bar_label(bars, fmt="%.4f", padding=3)

        fig.suptitle(
            "Simulation Comparison: " + " vs ".join(datasets.keys()),
            fontsize=14,
            fontweight="bold"
        )

        plt.tight_layout()

        safe_name = (
            metric.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("/", "_")
        )
        output_path = base_dir / f"comparison_{safe_name}.png"

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )
        plt.close(fig)

        print(f"Saved comparison chart: {output_path}")


for base_dir in selected_dirs:
    compare_trajectory(base_dir)