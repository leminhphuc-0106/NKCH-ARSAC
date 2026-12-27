"""Tiện ích nạp mô hình và VecNormalize từ cây kết quả."""

import json
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.environment import RewardConfig
from src.simulation.paths import RESULTS_DIR

OBS_DIM = 14
ACTION_DIM = 2


class SpaceOnlyEnv(gym.Env):
    """Môi trường rỗng chỉ để VecNormalize biết không gian quan sát.

    VecNormalize cần một môi trường để khởi tạo/khôi phục thống kê chuẩn hóa;
    môi trường này không mô phỏng gì, chỉ trả về quan sát 0 và reward 0.
    """

    def __init__(self, obs_dim, action_dim):
        """Khai báo không gian quan sát/hành động theo kích thước cho trước."""
        super().__init__()
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            -1.0, 1.0, (action_dim,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        """Trả về quan sát 0 làm trạng thái khởi tạo giả lập."""
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        """Không bao giờ kết thúc; trả về quan sát 0 và reward 0."""
        return (
            np.zeros(self.observation_space.shape, dtype=np.float32),
            0.0,
            False,
            False,
            {},
        )


def load_json(path):
    """Đọc file JSON, trả về ``None`` nếu không đọc/parse được."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def reward_config_from(name):
    """Tạo cấu hình reward từ tên đã lưu trong training_config.json.

    Ánh xạ tên (legacy/corrected_v1/corrected_v2/corrected_v3) sang factory
    tương ứng; nếu không nhận ra thì mặc định dùng ``corrected_v3``.
    """
    factories = {
        "legacy": RewardConfig.legacy,
        "corrected_v1": RewardConfig.corrected_v1,
        "corrected_v2": RewardConfig.corrected_v2,
        "corrected_v3": RewardConfig.corrected_v3,
    }
    return factories.get(name, RewardConfig.corrected_v3)()


def find_training_config(model_path):
    """Tìm training_config.json gần nhất trong cây kết quả.

    Duyệt từ thư mục chứa mô hình lên các thư mục cha cho tới khi gặp thư mục
    gốc results hoặc gốc ổ đĩa.
    """
    model_path = Path(model_path).resolve()
    results_root = RESULTS_DIR.resolve()
    for parent in [model_path.parent, *model_path.parent.parents]:
        cfg = load_json(parent / "training_config.json")
        if cfg is not None:
            return cfg
        if parent == results_root or parent.parent == parent:
            break
    return None


def candidate_vec_files(model_path):
    """Liệt kê các file VecNormalize có thể đi kèm một mô hình (đã lọc trùng)."""
    p = Path(model_path)
    # Bỏ đuôi ".zip" để ghép tên file .vecnormalize.pkl cùng thư mục.
    stem = Path(str(p)[:-4]) if str(p).lower().endswith(".zip") else p
    candidates = [
        Path(str(stem) + ".vecnormalize.pkl"),
        p.parent / "final_vecnormalize.pkl",
        p.parent / "best_vecnormalize.pkl",
        p.parent / "vecnormalize.pkl",
    ]
    out = []
    seen = set()
    for c in candidates:
        if c.exists() and c not in seen:
            out.append(c)
            seen.add(c)
    return out


def load_vec_for_dims(vec_path, obs_dim, action_dim):
    """Nạp VecNormalize và kiểm tra số chiều quan sát khớp với mô hình.

    Returns:
        tuple: ``(vec, None)`` nếu thành công, hoặc ``(None, lý_do_lỗi)`` nếu
        không nạp được hoặc sai số chiều.
    """
    dummy = DummyVecEnv([lambda: SpaceOnlyEnv(obs_dim, action_dim)])
    try:
        vec = VecNormalize.load(str(vec_path), dummy)
        # Tắt cập nhật thống kê và chuẩn hóa reward khi dùng để đánh giá.
        vec.training = False
        vec.norm_reward = False
        if tuple(vec.obs_rms.mean.shape) != (obs_dim,):
            return None, (
                f"VecNormalize obs dim {vec.obs_rms.mean.shape} "
                f"!= model obs dim {obs_dim}"
            )
        return vec, None
    except Exception as exc:
        return None, f"VecNormalize load failed: {exc}"


def termination_reason(info, terminated, truncated):
    """Suy ra nhãn lý do kết thúc episode từ các cờ trong ``info``."""
    if terminated:
        p = bool(info.get("position_violation", False))
        v = bool(info.get("velocity_violation", False))
        if p and v:
            return "position+velocity_limit"
        if p:
            return "position_limit"
        if v:
            return "velocity_limit"
        return "terminated_other"
    if truncated:
        return "time_limit_truncated"
    return "unknown"
