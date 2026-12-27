"""Quản lý thư mục đầu ra của một lần huấn luyện."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    run_dir: Path
    checkpoints: Path
    best: Path
    evaluation: Path
    logs: Path


def create_run_paths(config):
    """Tạo thư mục riêng cho lần chạy và trả về các đường dẫn đầu ra."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Phân tách rõ thư mục kết quả giữa hai chế độ huấn luyện để người dùng
    # nhận biết model Adaptive và Non-Adaptive ngay khi duyệt results/.
    mode_dir = (
        "adaptive" if config.adaptive_reward_enabled else "non_adaptive"
    )
    run_dir = (
        config.result_root
        / config.algorithm_name
        / mode_dir
        / f"run_{run_id}"
    )

    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(
            f"Refusing to overwrite existing run directory: {run_dir}"
        )

    paths = RunPaths(
        run_id=run_id,
        run_dir=run_dir,
        checkpoints=run_dir / "checkpoints",
        best=run_dir / "best_model",
        evaluation=run_dir / "evaluation",
        logs=run_dir / "logs",
    )

    for folder in [
        paths.run_dir,
        paths.checkpoints,
        paths.best,
        paths.evaluation,
        paths.logs,
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    return paths
