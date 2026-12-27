"""Khởi tạo mô hình Stable-Baselines3 cho cấu hình đã chọn."""


def make_model(config, training_env, log_dir):
    """Khởi tạo mô hình thuật toán đã chọn với cấu hình tương ứng."""
    algorithm_cls = config.algorithm_class
    params = dict(config.algorithm_params)
    policy = params.pop("policy", "MlpPolicy")

    return algorithm_cls(
        policy,
        training_env,
        tensorboard_log=str(log_dir / "tensorboard"),
        verbose=1,
        seed=config.seed,
        device=config.device,
        **params,
    )
