"""Điều phối toàn bộ quy trình huấn luyện, kiểm định và đánh giá cuối."""

import json

import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.config.env_config import MAX_STEPS
from src.config.train_config import CONFIG
from src.environment import Robot2REnv
from src.evaluation import evaluate_dataset
from src.training.adaptive_reward_callback import AdaptiveRewardCallback
from src.training.callback import TrainingCallback
from src.training.config_io import save_training_configuration
from src.training.env_factory import make_training_environment
from src.training.episode_limit import EpisodeLimitCallback
from src.training.model_factory import make_model
from src.training.nominal import nominal_parameter_row
from src.training.paths import create_run_paths
from src.training.seeding import set_global_seed


def main(config=None):
    """Điều phối toàn bộ quy trình huấn luyện, kiểm định và đánh giá cuối."""
    if config is None:
        config = CONFIG
    set_global_seed(config.seed)
    training_mode = (
        "ADAPTIVE" if config.adaptive_reward_enabled else "NON-ADAPTIVE"
    )

    print(
        "\n"
        "==================================================\n"
        f"DÙNG CHUNG {config.algorithm_name} - THAM SỐ DANH ĐỊNH CỐ ĐỊNH\n"
        f"CHẾ ĐỘ: {training_mode}\n"
        "==================================================\n"
    )

    total_timesteps = config.total_train_timesteps
    if total_timesteps <= 0:
        raise ValueError("TOTAL_TRAIN_TIMESTEPS must be positive.")

    nominal_df = pd.DataFrame([nominal_parameter_row()])

    paths = create_run_paths(config)
    save_training_configuration(config, paths, total_timesteps)

    print("Cấu hình huấn luyện:")
    print(f"Thuật toán           : {config.algorithm_name}")
    print("Chế độ tham số       : nominal_fixed")
    print(f"Số episode huấn luyện : {config.train_episodes:,}")
    print(
        f"Quỹ đạo mỗi episode   : "
        f"{'ngẫu nhiên theo loại + tham số' if config.randomize_trajectory else 'cố định'}"
    )
    print(f"Giới hạn bước/episode : {MAX_STEPS:,}")
    print(f"Cận trên timestep     : {total_timesteps:,}")
    convergence = config.convergence
    if convergence.enabled:
        target_text = (
            "không đặt"
            if convergence.target_score is None
            else f"{convergence.target_score:.6f}"
        )
        print(
            "Tiêu chí hội tụ chung : "
            f"selection_score <= {target_text} | "
            "terminated_fraction <= "
            f"{convergence.max_terminated_fraction:.2f} | "
            f"streak={convergence.streak_evals} lần | "
            f"window={convergence.window_evals} lần | "
            f"sàn={convergence.min_episodes:,} episode / "
            f"{convergence.min_timesteps:,} timestep | "
            f"patience={convergence.patience_evals} lần | "
            f"min_delta={convergence.min_delta}"
        )
    else:
        print(
            "Tiêu chí hội tụ chung : TẮT "
            "(chỉ dừng theo giới hạn episode)"
        )
    print(
        "\nQUAN TRỌNG:")
    print("Tất cả episode dùng cùng tham số robot danh định cố định.")
    print(
        "Early stopping chỉ dừng khi đạt tiêu chí hội tụ chung hoặc "
        "không còn cải thiện; nếu không, huấn luyện dừng ở giới hạn episode."
    )

    training_env = make_training_environment(config)
    model = make_model(config, training_env, paths.logs)

    callback = TrainingCallback(
        validation_subset_df=nominal_df,
        config=config,
        paths=paths,
        verbose=1,
    )

    callbacks = [callback]
    adaptive_callback = None
    if config.adaptive_reward_enabled:
        print(
            "\n[ADAPTIVE REWARD] Bật PPO Actor-Critic LSTM, "
            f"cập nhật trọng số reward sau mỗi "
            f"{config.adaptive_reward_freq} episode."
        )
        if config.adaptive_reward_early_stop_enabled:
            print(
                "[ADAPTIVE REWARD] Early stopping: "
                f"window={config.adaptive_reward_early_stop_window} episode | "
                f"target_meta_reward="
                f"{config.adaptive_reward_early_stop_target_reward} | "
                f"patience={config.adaptive_reward_early_stop_patience} "
                "lần đánh giá | "
                f"min_delta={config.adaptive_reward_early_stop_min_delta}"
            )
        adaptive_callback = AdaptiveRewardCallback(
            config=config,
            paths=paths,
            verbose=1,
        )
        callbacks.append(adaptive_callback)

    # Callback giới hạn đặt cuối cùng để episode cuối cùng vẫn được
    # log/adaptive xử lý trước khi dừng đúng tổng số episode huấn luyện.
    episode_callback = EpisodeLimitCallback(
        max_episodes=config.train_episodes,
        verbose=1,
    )
    callbacks.append(episode_callback)

    print(
        "\n"
        "==================================================\n"
        f"BẮT ĐẦU HUẤN LUYỆN {config.algorithm_name} DÙNG CHUNG\n"
        "==================================================\n"
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        log_interval=10,
        progress_bar=True,
    )

    # Ghi nốt các chỉ số còn lại (nếu tổng timestep không chia hết chu kỳ log).
    callback.flush_metrics()
    if adaptive_callback is not None:
        adaptive_callback.finalize()
    convergence_report = callback.finalize_convergence_report()

    actual_timesteps = int(model.num_timesteps)
    completed_episodes = int(episode_callback.episode_count)
    print(
        f"\n[TRẠNG THÁI HỘI TỤ] status={convergence_report['status']} | "
        f"stop_reason={convergence_report['stop_reason']} | "
        f"validation_evals={convergence_report['validation_evals']} | "
        f"timesteps={actual_timesteps:,} | "
        f"episodes={completed_episodes:,}"
    )

    # Mỗi lần huấn luyện xong lưu một mô hình cuối cùng cùng thống kê
    # chuẩn hóa quan sát để mô phỏng tái sử dụng.
    final_model_path = paths.run_dir / "final_model"
    final_vecnormalize_path = paths.run_dir / "final_vecnormalize.pkl"
    model.save(str(final_model_path))
    training_env.save(str(final_vecnormalize_path))
    with open(
        paths.run_dir / "final_model_info.json", "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "model": str(final_model_path.with_suffix(".zip")),
                "vecnormalize": str(final_vecnormalize_path),
                "algorithm": config.algorithm_name,
                "training_mode": (
                    "adaptive"
                    if config.adaptive_reward_enabled
                    else "non_adaptive"
                ),
                "total_timesteps": total_timesteps,
                "actual_timesteps": actual_timesteps,
                "completed_episodes": completed_episodes,
                "randomize_trajectory": bool(config.randomize_trajectory),
                "max_episode_steps": MAX_STEPS,
                "run_id": paths.run_id,
                "adaptive_reward_enabled": config.adaptive_reward_enabled,
                "adaptive_reward_alpha": (
                    config.adaptive_reward_alpha
                    if config.adaptive_reward_enabled
                    else None
                ),
                "adaptive_reward_early_stop": (
                    adaptive_callback.early_stop_summary()
                    if adaptive_callback is not None
                    else None
                ),
                "convergence": config.convergence.as_dict(),
                "convergence_early_stop": (
                    callback.policy_early_stop_summary()
                ),
                "convergence_report": str(
                    paths.run_dir / "convergence_report.json"
                ),
            },
            f,
            indent=4,
        )
    print(f"\n[ĐÃ LƯU MÔ HÌNH CUỐI] {final_model_path}.zip")
    print(f"[ĐÃ LƯU CHUẨN HÓA] {final_vecnormalize_path}")

    if config.save_replay_buffer and hasattr(
        model, "save_replay_buffer"
    ):
        model.save_replay_buffer(str(paths.run_dir / "replay_buffer.pkl"))

    print("\nHuấn luyện hoàn tất.")

    best_model_path = paths.best / "best_model.zip"
    best_vecnormalize_path = paths.best / "best_vecnormalize.pkl"

    if not best_model_path.exists():
        # Không có checkpoint validation định kỳ: dùng chính mô hình cuối
        # của lần chạy để đánh giá, tránh lưu trùng thành nhiều mô hình.
        print("\nKhông có checkpoint tốt nhất định kỳ.")
        print("Dùng mô hình cuối đã lưu để đánh giá.")
        best_model_path = final_model_path.with_suffix(".zip")
        best_vecnormalize_path = final_vecnormalize_path

    print("\nĐang tải mô hình đã chọn...")
    best_model = config.algorithm_class.load(
        str(best_model_path),
        device=config.device,
    )

    best_normalization_env = VecNormalize.load(
        str(best_vecnormalize_path),
        DummyVecEnv([
            lambda: Robot2REnv(reward_config=config.reward_config)
        ]),
    )
    best_normalization_env.training = False
    best_normalization_env.norm_reward = False

    print("\nĐang chạy đánh giá Validation đầy đủ...")
    evaluate_dataset(
        model=best_model,
        normalization_env=best_normalization_env,
        dataframe=nominal_df,
        dataset_name="Validation",
        config=config,
        evaluation_dir=paths.evaluation,
        save_trace=False,
    )

    if config.run_final_test:
        print(
            "\n"
            "==================================================\n"
            "KIỂM TRA CUỐI\n"
            "=================================================="
        )
        evaluate_dataset(
            model=best_model,
            normalization_env=best_normalization_env,
            dataframe=nominal_df,
            dataset_name="Test",
            config=config,
            evaluation_dir=paths.evaluation,
            save_trace=config.save_test_traces,
        )

    final_metadata = {
        "run_id": paths.run_id,
        "best_model": str(best_model_path),
        "best_normalization": str(best_vecnormalize_path),
        "algorithm": config.algorithm_name,
        "training_mode": (
            "adaptive"
            if config.adaptive_reward_enabled
            else "non_adaptive"
        ),
        "parameter_mode": "nominal_fixed",
        "domain_randomization": False,
        "randomize_trajectory": bool(config.randomize_trajectory),
        "train_episodes": config.train_episodes,
        "completed_episodes": completed_episodes,
        "total_train_timesteps": total_timesteps,
        "actual_train_timesteps": actual_timesteps,
        "test_executed": config.run_final_test,
        "adaptive_reward_enabled": config.adaptive_reward_enabled,
        "adaptive_reward_alpha": (
            config.adaptive_reward_alpha
            if config.adaptive_reward_enabled
            else None
        ),
        "adaptive_reward_checkpoint": (
            str(paths.run_dir / "adaptive_reward_model.pt")
            if config.adaptive_reward_enabled
            else None
        ),
        "adaptive_reward_early_stop": (
            adaptive_callback.early_stop_summary()
            if adaptive_callback is not None
            else None
        ),
        "convergence": config.convergence.as_dict(),
        "convergence_early_stop": callback.policy_early_stop_summary(),
        "convergence_report": str(
            paths.run_dir / "convergence_report.json"
        ),
    }

    with open(
        paths.run_dir / "run_summary.json", "w", encoding="utf-8"
    ) as f:
        json.dump(final_metadata, f, indent=4)

    training_env.close()
    best_normalization_env.close()

    print(
        "\n"
        "==================================================\n"
        "HOÀN TẤT TẤT CẢ TÁC VỤ\n"
        f"THƯ MỤC KẾT QUẢ: {paths.run_dir}\n"
        "=================================================="
    )
