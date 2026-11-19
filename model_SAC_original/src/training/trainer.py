"""Quy trình huấn luyện Shared SAC với domain randomization."""

import random

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.config.path_config import ConfigPath
from src.config.robot_config import DEFAULT_PARAMETER_NAMES, SimulationConfig
from src.config.training_config import ConfigTraining
from src.data.parameter_data import (
    load_pass_parameter_sets,
    split_parameter_sets,
)
from src.env.parameter_sampler import ParameterEpisodeSampler
from src.env.robot_2r_env import Robot2REnv
from src.training.callback import SACTrainingCallback

# Ba cột cờ PASS bắt buộc trong file Excel.
PASS_COLUMNS = [
    "Pass_Vmin_nonnegative_Vdotmax_nonpositive",
    "M_positive_definite",
    "Calculation_valid",
]


def set_global_seed(seed):
    """Đặt seed cho random/numpy/torch để kết quả có thể tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_training_environment(train_df):
    """Tạo chuỗi wrapper môi trường huấn luyện.

    Chuỗi: ``Robot2REnv -> ParameterEpisodeSampler -> Monitor -> DummyVecEnv -> VecNormalize``.

    - ``ParameterEpisodeSampler`` đổi bộ tham số vật lý mỗi episode.
    - ``Monitor`` ghi lại return/length của episode.
    - ``VecNormalize`` chuẩn hóa quan sát và phần thưởng.
    """
    def _make_env():
        base_env = Robot2REnv()
        sampler_env = ParameterEpisodeSampler(
            env=base_env,
            parameter_dataframe=train_df,
            seed=ConfigTraining.SEED,
            episodes_per_parameter=ConfigTraining.EPISODES_PER_PARAMETER,
        )
        return Monitor(
            sampler_env,
            filename=None,
            info_keywords=("pass_index", "excel_trial"),
        )

    dummy_env = DummyVecEnv([_make_env])
    return VecNormalize(
        dummy_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=ConfigTraining.GAMMA,
    )


def main():
    MAX_DATA = 100
    """Chạy toàn bộ quy trình: nạp dữ liệu, chia tập, huấn luyện và lưu kết quả."""
    ConfigPath.create_directories()
    set_global_seed(ConfigTraining.SEED)

    # Số bước mỗi episode (dt, episode_time lấy từ cấu hình mặc định).
    max_steps = SimulationConfig().max_steps

    print(
        "\n"
        "==================================================\n"
        "HUẤN LUYỆN SHARED SAC - DOMAIN RANDOMIZATION\n"
        "==================================================\n"
    )

    # --------------------------------------------------------
    # 1. Nạp dữ liệu PASS và chia Train/Validation/Test.
    # --------------------------------------------------------
    pass_df = load_pass_parameter_sets(
        parameter_names=DEFAULT_PARAMETER_NAMES,
        pass_columns=PASS_COLUMNS,
    )
    # Giới hạn số lượng dữ liệu PASS được sử dụng.
    pass_df = pass_df.sample(
        n=min(MAX_DATA, len(pass_df)),
        random_state=ConfigTraining.SEED
    ).reset_index(drop=True)

    print(f"Tổng số mẫu PASS được sử dụng: {len(pass_df)}")
    train_df, validation_df, test_df = split_parameter_sets(pass_df)

    # --------------------------------------------------------
    # 2. Tạo tập con validation cố định để đánh giá định kỳ.
    # --------------------------------------------------------
    validation_rng = np.random.default_rng(ConfigTraining.SEED + 1)
    subset_size = min(ConfigTraining.VALIDATION_SUBSET_SIZE, len(validation_df))
    selected_indices = validation_rng.choice(
        len(validation_df), size=subset_size, replace=False
    )
    validation_subset_df = (
        validation_df.iloc[selected_indices].copy().reset_index(drop=True)
    )
    validation_subset_df.to_csv(
        ConfigPath.SPLIT_DIR / "validation_subset.csv", index=False
    )

    # --------------------------------------------------------
    # 3. Tính tổng số bước huấn luyện.
    # --------------------------------------------------------
    total_timesteps = ConfigTraining.TOTAL_TRAIN_TIMESTEPS
    if total_timesteps is None:
        total_timesteps = (
            len(train_df)
            * max_steps
            * ConfigTraining.TRAIN_PASSES
            * ConfigTraining.EPISODES_PER_PARAMETER
        )
    if total_timesteps <= 0:
        raise ValueError("TOTAL_TRAIN_TIMESTEPS phải dương.")

    print("\n===== CẤU HÌNH HUẤN LUYỆN =====")
    print(f"Số bộ tham số huấn luyện : {len(train_df):,}")
    print(f"Số bộ tham số kiểm định  : {len(validation_df):,}")
    print(f"Số bộ tham số kiểm thử   : {len(test_df):,}")
    print(f"Số bước mỗi episode      : {max_steps:,}")
    print(f"Số lượt huấn luyện       : {ConfigTraining.TRAIN_PASSES}")
    print(
        "Số episode/bộ tham số     : "
        f"{ConfigTraining.EPISODES_PER_PARAMETER}"
    )
    print(f"Tổng số bước huấn luyện  : {total_timesteps:,}")
    print(
        "\nLưu ý: mỗi lượt sẽ duyệt hết tập Train một lần; "
        "điều này không đồng nghĩa SAC đã hội tụ."
    )

    # --------------------------------------------------------
    # 4. Tạo môi trường huấn luyện và MỘT mô hình SAC dùng chung.
    # --------------------------------------------------------
    training_env = make_training_environment(train_df)

    model = SAC(
        policy="MlpPolicy",
        env=training_env,
        learning_rate=ConfigTraining.LEARNING_RATE,
        buffer_size=ConfigTraining.BUFFER_SIZE,
        learning_starts=ConfigTraining.LEARNING_STARTS,
        batch_size=ConfigTraining.BATCH_SIZE,
        tau=ConfigTraining.TAU,
        gamma=ConfigTraining.GAMMA,
        train_freq=ConfigTraining.TRAIN_FREQ,
        gradient_steps=ConfigTraining.GRADIENT_STEPS,
        ent_coef="auto",
        policy_kwargs={"net_arch": ConfigTraining.NET_ARCH},
        tensorboard_log=str(ConfigPath.LOG_DIR / "tensorboard"),
        verbose=1,
        seed=ConfigTraining.SEED,
        device=ConfigTraining.DEVICE,
    )

    callback = SACTrainingCallback(
        validation_df=validation_df,
        validation_subset_df=validation_subset_df,
        eval_freq=ConfigTraining.EVAL_FREQ,
        checkpoint_freq=ConfigTraining.CHECKPOINT_FREQ,
        verbose=1,
    )

    # --------------------------------------------------------
    # 5. Huấn luyện.
    # --------------------------------------------------------
    print(
        "\n"
        "==================================================\n"
        "BẮT ĐẦU HUẤN LUYỆN SHARED SAC\n"
        "==================================================\n"
    )
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        log_interval=100,
        progress_bar=True,
    )

    # --------------------------------------------------------
    # 6. Lưu mô hình cuối cùng.
    # --------------------------------------------------------
    model.save(str(ConfigPath.RUN_DIR / "final_model"))
    training_env.save(str(ConfigPath.RUN_DIR / "final_vecnormalize.pkl"))
    if ConfigTraining.SAVE_REPLAY_BUFFER:
        model.save_replay_buffer(
            str(ConfigPath.RUN_DIR / "replay_buffer.pkl")
        )
    print("\nHuấn luyện hoàn tất.")
