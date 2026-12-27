"""Cấu hình huấn luyện cho robot 2R.

Chọn giải thuật bằng ``ALGORITHM`` và chỉnh siêu tham số tương ứng trong
``ALGORITHM_HYPERPARAMETERS``. Các giải thuật hỗ trợ nằm trong
``ALGORITHMS`` (có thể thêm giải thuật khác của Stable-Baselines3 tại đây).
"""

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3

from adaptive_reward.ppo import AdaptiveRewardPPOConfig
from src.config.env_config import MAX_STEPS
from src.environment.reward import RewardConfig


# Thư mục gốc của dự án huấn luyện (``trainning``). File này nằm ở
# ``trainning/src/config/train_config.py`` nên parents[2] là ``trainning``.
BASE_DIR = Path(__file__).resolve().parents[2]


# ============================================================
# CÁC GIẢI THUẬT ĐƯỢC HỖ TRỢ
# ============================================================

ALGORITHMS = {
    "SAC": SAC,
    "TD3": TD3,
    "DDPG": DDPG,
    "PPO": PPO,
    "A2C": A2C,
}

ALGORITHM = "PPO"


# ============================================================
# SIÊU THAM SỐ CHUNG
# ============================================================

# gamma: hệ số chiết khấu phần thưởng; learning_rate: tốc độ học mặc định.
COMMON_HYPERPARAMETERS = {
    "gamma": 0.99,
    "learning_rate": 1e-4,
}


# ============================================================
# SIÊU THAM SỐ RIÊNG THEO GIẢI THUẬT
# ============================================================

ALGORITHM_HYPERPARAMETERS = {

    "SAC": {
        **COMMON_HYPERPARAMETERS,
        "buffer_size": 100_000,
        "batch_size": 256,
        "learning_starts": 30_000,
        "tau": 0.005,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "policy_kwargs": {"net_arch": [256, 256]},
    },

    "TD3": {
        **COMMON_HYPERPARAMETERS,
        "buffer_size": 100_000,
        "batch_size": 256,
        "learning_starts": 30_000,
        "tau": 0.005,
        "train_freq": 1,
        "gradient_steps": 1,
        "policy_delay": 2,
        "target_policy_noise": 0.2,
        "target_noise_clip": 0.5,
        "policy_kwargs": {"net_arch": [256, 256]},
    },

    "DDPG": {
        **COMMON_HYPERPARAMETERS,
        "buffer_size": 100_000,
        "batch_size": 256,
        "learning_starts": 30_000,
        "tau": 0.005,
        "train_freq": 1,
        "gradient_steps": 1,
        "policy_kwargs": {"net_arch": [256, 256]},
    },

    "PPO": {
        **COMMON_HYPERPARAMETERS,
        "n_steps": 2048,
        "batch_size": 256,
        "n_epochs": 10,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": {
            "net_arch": {
                "pi": [256, 256],
                "vf": [256, 256],
            }
        },
    },

    "A2C": {
        **COMMON_HYPERPARAMETERS,
        "n_steps": 32,
        "gae_lambda": 0.95,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": {
            "net_arch": {
                "pi": [256, 256],
                "vf": [256, 256],
            }
        },
    },
}


def resolve_algorithm():
    """Trả về (tên, lớp giải thuật, bản sao siêu tham số) đang chọn."""
    name = ALGORITHM.upper()

    if name not in ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm '{ALGORITHM}'. "
            f"Available: {sorted(ALGORITHMS)}"
        )

    return name, ALGORITHMS[name], copy.deepcopy(ALGORITHM_HYPERPARAMETERS[name])


@dataclass(frozen=True)
class ConvergenceCriteria:
    """Tiêu chí hội tụ chung cho mọi thuật toán điều khiển.

    Điểm hội tụ được đo trên tập validation cố định bằng
    ``selection_score = mean_rmse + 10 * terminated_fraction`` (càng nhỏ càng
    tốt). Vì đại lượng này không phụ thuộc thang reward nên dùng chung được
    cho cả chế độ adaptive và non-adaptive, cũng như giữa các thuật toán
    SAC/TD3/DDPG/PPO/A2C.

    Early stopping kích hoạt khi đạt điểm mục tiêu liên tiếp ``streak_evals``
    lần đánh giá hoặc khi điểm không còn cải thiện quá ``min_delta`` trong
    ``patience_evals`` lần đánh giá, sau khi đã vượt sàn tối thiểu
    ``min_episodes`` và ``min_timesteps``.
    """

    enabled: bool = True
    target_score: Optional[float] = 0.001
    max_terminated_fraction: float = 0.0
    streak_evals: int = 2
    window_evals: int = 2
    min_episodes: int = 200
    min_timesteps: int = 100_000
    enable_no_improvement: bool = True
    patience_evals: int = 6
    min_delta: float = 1e-3

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("convergence.enabled must be a boolean.")
        if self.target_score is not None and not math.isfinite(
            self.target_score
        ):
            raise ValueError(
                "convergence.target_score must be finite or None."
            )
        if not 0.0 <= self.max_terminated_fraction <= 1.0:
            raise ValueError(
                "convergence.max_terminated_fraction must be in [0, 1]."
            )
        if self.streak_evals <= 0:
            raise ValueError("convergence.streak_evals must be positive.")
        if self.window_evals <= 0:
            raise ValueError("convergence.window_evals must be positive.")
        if self.min_episodes < 0:
            raise ValueError("convergence.min_episodes must be non-negative.")
        if self.min_timesteps < 0:
            raise ValueError(
                "convergence.min_timesteps must be non-negative."
            )
        if not isinstance(self.enable_no_improvement, bool):
            raise ValueError(
                "convergence.enable_no_improvement must be a boolean."
            )
        if self.patience_evals <= 0:
            raise ValueError("convergence.patience_evals must be positive.")
        if self.min_delta < 0.0:
            raise ValueError("convergence.min_delta must be non-negative.")

    def as_dict(self):
        """Trả về cấu hình tiêu chí hội tụ dạng JSON-serializable."""
        return {
            "enabled": bool(self.enabled),
            "target_score": (
                None
                if self.target_score is None
                else float(self.target_score)
            ),
            "max_terminated_fraction": float(self.max_terminated_fraction),
            "streak_evals": int(self.streak_evals),
            "window_evals": int(self.window_evals),
            "min_episodes": int(self.min_episodes),
            "min_timesteps": int(self.min_timesteps),
            "enable_no_improvement": bool(self.enable_no_improvement),
            "patience_evals": int(self.patience_evals),
            "min_delta": float(self.min_delta),
        }


# ============================================================
# CẤU HÌNH HUẤN LUYỆN CHUNG
# ============================================================

@dataclass(frozen=True)
class TrainingConfig:
    """Cấu hình bất biến cho một lần huấn luyện.

    Gồm thông tin thí nghiệm, seed tái lập, số episode, cấu hình reward, chu kỳ
    log/validation/checkpoint và các tùy chọn lưu trữ/thiết bị. Chu kỳ log và
    validation mặc định ``None`` sẽ được suy ra bằng 10% tổng số timestep.
    """

    # Thí nghiệm và thư mục kết quả
    experiment_name: str = "corrected_v3"
    result_root: Path = BASE_DIR / "results"

    # Tái lập kết quả
    seed: int = 42

    # Tập huấn luyện: tổng số episode cố định theo yêu cầu.
    train_episodes: int = 8_000
    # Mỗi episode chọn ngẫu nhiên loại quỹ đạo, tham số hình học, chu kỳ T và
    # số bước tương ứng (bị chặn bởi MAX_STEPS).
    randomize_trajectory: bool = True

    # Phần thưởng và chuẩn hóa
    # Phần thưởng cũ vẫn là mặc định của môi trường để tái lập các thí
    # nghiệm đã lưu bằng Robot2REnv(); huấn luyện mới dùng corrected_v3
    # (đo độ mượt trên lệnh mô-men yêu cầu, không bị bộ lọc che).
    reward_config: RewardConfig = field(
        default_factory=RewardConfig.corrected_v3
    )

    # Môi trường đã chuẩn hóa sai lệch bám quỹ đạo theo thang đo vật lý,
    # nên chỉ chuẩn hóa quan sát, không chuẩn hóa phần thưởng.
    norm_reward: bool = False

    # Ghi chỉ số huấn luyện (loss, reward, ...) ra terminal và CSV.
    # ``None`` nghĩa là tự tính bằng 10% tổng số bước huấn luyện.
    metrics_log_freq: Optional[int] = None

    # Kiểm định và điểm kiểm tra.
    # ``None`` nghĩa là tự tính bằng 10% tổng số bước huấn luyện.
    eval_freq: Optional[int] = None
    checkpoint_freq: int = 20_000

    # Tiêu chí hội tụ chung và early stopping cho quá trình huấn luyện
    # thuật toán điều khiển. Cùng một tiêu chí được dùng cho mọi thuật toán.
    convergence: ConvergenceCriteria = field(
        default_factory=ConvergenceCriteria
    )

    # Cập nhật trọng số reward bằng Adaptive Reward Agent (chỉ PPO
    # Actor-Critic LSTM). Sau mỗi
    # ``adaptive_reward_freq`` episode (N) callback tổng hợp thông tin N
    # episode, Actor LSTM tạo 6 hành động trong [-1, 1] và cập nhật tương đối
    # 6 trọng số reward; trọng số mới dùng cho N episode kế tiếp.
    # ``adaptive_reward_alpha`` là hệ số nhân cho log-step tối đa.
    # ``adaptive_reward_ppo`` chứa siêu tham số PPO cho Adaptive Reward Agent.
    adaptive_reward_enabled: bool = False
    adaptive_reward_freq: int = 20
    adaptive_reward_model_path: Optional[Path] = None
    adaptive_reward_alpha: float = 1.0
    adaptive_reward_ppo: AdaptiveRewardPPOConfig = field(
        default_factory=AdaptiveRewardPPOConfig
    )

    # Early stopping cho thành phần Adaptive Reward (không dừng huấn luyện
    # SAC/TD3/PPO của robot). Khi dừng, 6 trọng số reward được giữ cố định và
    # robot tiếp tục huấn luyện với các trọng số đó.
    # Điều kiện đánh giá theo meta reward (meta reward = -tổng 6 chi phí, càng
    # gần 0 càng tốt):
    # - Điều kiện 1: Mean meta reward của ``window`` episode gần nhất >=
    #   target_reward.
    # - Điều kiện 2: Mean meta reward không cải thiện vượt quá ``min_delta``
    #   trong ``patience`` lần đánh giá (mỗi lần adaptive cập nhật) liên tiếp.
    # Ngưỡng tuyệt đối phụ thuộc mạnh vào thang 6 thành phần chi phí (nhất là
    # chi phí độ mượt sau khi đổi sang lệnh mô-men yêu cầu). Đặt None để chỉ
    # dùng điều kiện không còn cải thiện; muốn dùng điều kiện ngưỡng thì cần
    # hiệu chuẩn lại từ log của một lần chạy thăm dò.
    adaptive_reward_early_stop_enabled: bool = True
    adaptive_reward_early_stop_window: int = 4
    adaptive_reward_early_stop_target_reward: Optional[float] = None
    adaptive_reward_early_stop_patience: int = 20
    adaptive_reward_early_stop_min_delta: float = 0.005
    # Không cho early stopping kích hoạt trước khi PPO đã thực hiện tối thiểu
    # chừng này lần cập nhật, để Actor-Critic có cơ hội học thật sự.
    adaptive_reward_early_stop_min_ppo_updates: int = 20

    # Thiết bị và lưu trữ
    device: str = "auto"

    # Replay buffer có thể rất lớn, chỉ lưu khi thực sự cần (chỉ áp dụng
    # cho giải thuật off-policy như SAC/TD3/DDPG).
    save_replay_buffer: bool = False

    # Đánh giá cuối
    run_final_test: bool = True
    save_test_traces: bool = False

    def __post_init__(self):
        """Kiểm tra cấu hình và suy ra các chu kỳ log/kiểm định còn trống."""
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.train_episodes <= 0:
            raise ValueError("train_episodes must be positive.")
        if not isinstance(self.randomize_trajectory, bool):
            raise ValueError("randomize_trajectory must be a boolean.")
        if self.checkpoint_freq <= 0:
            raise ValueError("checkpoint_freq must be positive.")
        if not isinstance(self.convergence, ConvergenceCriteria):
            raise ValueError(
                "convergence must be a ConvergenceCriteria instance."
            )
        if self.adaptive_reward_freq <= 0:
            raise ValueError("adaptive_reward_freq must be positive.")
        if not 0.0 <= self.adaptive_reward_alpha <= 1.0:
            raise ValueError(
                "adaptive_reward_alpha must be in the interval [0, 1]."
            )
        if not isinstance(self.adaptive_reward_early_stop_enabled, bool):
            raise ValueError(
                "adaptive_reward_early_stop_enabled must be a boolean."
            )
        if self.adaptive_reward_early_stop_window <= 0:
            raise ValueError(
                "adaptive_reward_early_stop_window must be positive."
            )
        if self.adaptive_reward_early_stop_patience <= 0:
            raise ValueError(
                "adaptive_reward_early_stop_patience must be positive."
            )
        if self.adaptive_reward_early_stop_min_delta < 0.0:
            raise ValueError(
                "adaptive_reward_early_stop_min_delta must be non-negative."
            )
        if self.adaptive_reward_early_stop_min_ppo_updates < 0:
            raise ValueError(
                "adaptive_reward_early_stop_min_ppo_updates must be "
                "non-negative."
            )
        if (
            self.adaptive_reward_early_stop_target_reward is not None
            and not math.isfinite(
                self.adaptive_reward_early_stop_target_reward
            )
        ):
            raise ValueError(
                "adaptive_reward_early_stop_target_reward must be finite "
                "or None."
            )

        # Chu kỳ mặc định = 10% tổng số timestep (ít nhất 1 bước).
        period = max(1, int(round(0.1 * self.total_train_timesteps)))
        if self.metrics_log_freq is None:
            object.__setattr__(self, "metrics_log_freq", period)
        elif self.metrics_log_freq <= 0:
            raise ValueError("metrics_log_freq must be positive.")
        if self.eval_freq is None:
            object.__setattr__(self, "eval_freq", period)
        elif self.eval_freq <= 0:
            raise ValueError("eval_freq must be positive.")

    @property
    def total_train_timesteps(self) -> int:
        """Cận trên tổng timestep = số episode × giới hạn bước mỗi episode.

        Do mỗi episode có thể ngắn hơn MAX_STEPS tùy quỹ đạo, quá trình huấn
        luyện được dừng chính xác theo số episode bằng EpisodeLimitCallback.
        """
        return self.train_episodes * MAX_STEPS

    @property
    def algorithm_name(self) -> str:
        """Tên giải thuật đang chọn (đã chuẩn hóa chữ hoa)."""
        return resolve_algorithm()[0]

    @property
    def algorithm_class(self):
        """Lớp giải thuật Stable-Baselines3 tương ứng với ``ALGORITHM``."""
        return resolve_algorithm()[1]

    @property
    def algorithm_params(self) -> dict:
        """Bản sao siêu tham số của giải thuật đang chọn."""
        return resolve_algorithm()[2]

    @property
    def gamma(self) -> float:
        """Hệ số chiết khấu dùng cho VecNormalize (khớp giải thuật)."""
        return float(self.algorithm_params.get("gamma", 0.99))

    @property
    def adaptive(self) -> bool:
        """Bí danh ngắn gọn của ``adaptive_reward_enabled`` (adaptive=True/False)."""
        return bool(self.adaptive_reward_enabled)


CONFIG = TrainingConfig()
