"""Xây dựng metadata và khám phá các mô hình đã huấn luyện."""

import re
from dataclasses import dataclass
from pathlib import Path

from src.config.train_config import ALGORITHMS
from src.environment import RewardConfig
from src.simulation.loading import (
    ACTION_DIM,
    OBS_DIM,
    candidate_vec_files,
    find_training_config,
    load_vec_for_dims,
    reward_config_from,
)
from src.simulation.paths import RESULTS_DIR

ALGORITHM_CLASSES = ALGORITHMS


@dataclass
class ModelRecord:
    """Thông tin mô tả một mô hình SB3 đã huấn luyện cùng VecNormalize đi kèm."""

    model_path: Path
    vec_path: Path
    algorithm: str
    obs_dim: int
    action_dim: int
    steps: int
    reward_config: RewardConfig
    config: dict
    kind: str
    name: str
    safe_id: str
    adaptive_reward: bool
    adaptive_alpha: float | None

    def label(self):
        """Chuỗi mô tả ngắn gọn dùng để hiển thị trong menu chọn mô hình."""
        mode = "Adaptive" if self.adaptive_reward else "Non-Adaptive"
        return (
            f"{self.name}  [{mode}, {self.algorithm}, {self.steps:,} timesteps, "
            f"obs={self.obs_dim}, act={self.action_dim}, "
            f"reward={self.reward_config.name}]"
        )


def build_record(model_path):
    """Dựng một ``ModelRecord`` từ đường dẫn file ``.zip`` (nếu hợp lệ).

    Kiểm tra file tồn tại, đọc training_config, nạp mô hình đúng lớp giải thuật,
    xác minh số chiều obs/action (14/2) và tìm VecNormalize phù hợp.

    Returns:
        tuple: ``(ModelRecord, None)`` khi hợp lệ, hoặc ``(None, lý_do)`` khi lỗi.
    """
    model_path = Path(model_path)
    if not model_path.exists() or model_path.suffix.lower() != ".zip":
        return None, f"Không phải file .zip: {model_path}"

    config = find_training_config(model_path)
    if not isinstance(config, dict):
        return None, "Không tìm thấy training_config.json có metadata thuật toán."

    action_mode = str(config.get("action_mode", "direct_torque"))
    if action_mode != "direct_torque":
        return None, (
            f"action_mode '{action_mode}' không còn được hỗ trợ; "
            "hãy huấn luyện lại mô hình với direct_torque."
        )

    algorithm_name = str(config.get("algorithm", "")).upper()
    algorithm_class = ALGORITHM_CLASSES.get(algorithm_name)
    if algorithm_class is None:
        supported = ", ".join(sorted(ALGORITHM_CLASSES))
        return None, (
            f"Thuật toán '{algorithm_name or 'không xác định'}' chưa hỗ trợ. "
            f"Các thuật toán hỗ trợ: {supported}"
        )

    try:
        model = algorithm_class.load(str(model_path), device="cpu")
    except Exception as exc:
        return None, f"{algorithm_name}.load thất bại: {exc}"

    obs_shape = tuple(getattr(model.observation_space, "shape", ()))
    act_shape = tuple(getattr(model.action_space, "shape", ()))
    if len(obs_shape) != 1 or len(act_shape) != 1:
        return None, f"Không gian không hỗ trợ: obs={obs_shape}, act={act_shape}"
    obs_dim = int(obs_shape[0])
    action_dim = int(act_shape[0])
    if obs_dim != OBS_DIM:
        return None, f"Obs dim {obs_dim} != {OBS_DIM}"
    if action_dim != ACTION_DIM:
        return None, f"Action dim {action_dim} != {ACTION_DIM}"

    vec_path = None
    reason = None
    for candidate in candidate_vec_files(model_path):
        vec, why = load_vec_for_dims(candidate, obs_dim, action_dim)
        if vec is not None:
            vec_path = candidate
            break
        reason = why
    if vec_path is None:
        return None, reason or "Không tìm thấy VecNormalize phù hợp."

    reward_name = ((config.get("reward_config") or {}).get("name")
                   if isinstance(config, dict) else None)
    reward_config = reward_config_from(reward_name)

    adaptive_cfg = config.get("adaptive_reward") or {}
    adaptive_reward = bool(
        (isinstance(adaptive_cfg, dict) and adaptive_cfg.get("enabled"))
        or config.get("adaptive_reward_enabled") is True
        or str(config.get("training_mode", "")).lower() == "adaptive"
    )
    adaptive_alpha = (
        float(adaptive_cfg["alpha"])
        if isinstance(adaptive_cfg, dict)
        and adaptive_cfg.get("alpha") is not None
        else None
    )
    if not adaptive_reward:
        results_root = RESULTS_DIR.resolve()
        for parent in [model_path.parent, *model_path.parent.parents]:
            if (parent / "adaptive_reward_model.pt").exists():
                adaptive_reward = True
                break
            if parent == results_root or parent.parent == parent:
                break

    try:
        rel = model_path.resolve().relative_to(RESULTS_DIR.resolve())
    except ValueError:
        rel = Path(model_path.name)
    # Phân loại mô hình: mô hình cuối, best hay checkpoint định kỳ.
    stem = model_path.stem.lower()
    kind = "final" if stem == "final_model" else (
        "best" if stem == "best_model" else "checkpoint"
    )
    rel_posix = Path(rel).as_posix()
    name = rel_posix
    # safe_id: tên file an toàn (chỉ giữ chữ/số/.-_) dùng để đặt tên thư mục.
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(Path(rel).with_suffix("")))

    return ModelRecord(
        model_path=model_path.resolve(),
        vec_path=vec_path.resolve(),
        algorithm=algorithm_name,
        obs_dim=obs_dim,
        action_dim=action_dim,
        steps=int(model.num_timesteps),
        reward_config=reward_config,
        config=config,
        kind=kind,
        name=name,
        safe_id=safe_id,
        adaptive_reward=adaptive_reward,
        adaptive_alpha=adaptive_alpha,
    ), None


def discover_models():
    """Quét toàn bộ thư mục results tìm các mô hình hợp lệ.

    Returns:
        tuple: ``(records, skipped)`` — danh sách ``ModelRecord`` hợp lệ (sắp
        theo thời gian sửa mới nhất) và danh sách ``(path, lý_do)`` bị bỏ qua.
    """
    records = []
    skipped = []
    # Chỉ nạp best_model (bỏ qua final_model và checkpoint định kỳ), sắp xếp
    # theo thời gian sửa giảm dần (mô hình mới lên đầu).
    zips = sorted(
        (
            p
            for p in RESULTS_DIR.rglob("*.zip")
            if p.stem.lower() == "best_model"
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in zips:
        record, reason = build_record(path)
        if record is None:
            skipped.append((path, reason))
        else:
            records.append(record)
    return records, skipped
