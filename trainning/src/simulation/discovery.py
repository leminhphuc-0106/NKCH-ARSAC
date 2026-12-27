"""Khám phá và chọn mô hình Stable-Baselines3 đã huấn luyện trong ``results``.

Module này chỉ gom lại API công khai; phần cài đặt nằm trong:

- ``src.simulation.paths``: đường dẫn dự án/kết quả.
- ``src.simulation.loading``: nạp VecNormalize, đọc config, chẩn đoán kết thúc.
- ``src.simulation.registry``: metadata và khám phá mô hình.
- ``src.simulation.menu``: menu chọn mô hình trên terminal.
"""

from src.simulation.loading import (
    ACTION_DIM,
    OBS_DIM,
    SpaceOnlyEnv,
    candidate_vec_files,
    find_training_config,
    load_json,
    load_vec_for_dims,
    reward_config_from,
    termination_reason,
)
from src.simulation.menu import print_menu, select_model
from src.simulation.paths import BASE_DIR, RESULTS_DIR
from src.simulation.registry import (
    ALGORITHM_CLASSES,
    ModelRecord,
    build_record,
    discover_models,
)

__all__ = [
    "ACTION_DIM",
    "OBS_DIM",
    "ALGORITHM_CLASSES",
    "BASE_DIR",
    "RESULTS_DIR",
    "ModelRecord",
    "SpaceOnlyEnv",
    "build_record",
    "candidate_vec_files",
    "discover_models",
    "find_training_config",
    "load_json",
    "load_vec_for_dims",
    "print_menu",
    "reward_config_from",
    "select_model",
    "termination_reason",
]
