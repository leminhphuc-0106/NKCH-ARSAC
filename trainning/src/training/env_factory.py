"""Tạo môi trường huấn luyện đã chuẩn hóa quan sát."""

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.config.env_config import MAX_STEPS
from src.environment import Robot2REnv


def make_training_environment(config):
    """Tạo môi trường robot có Monitor và chuẩn hóa quan sát cho huấn luyện."""
    def _make_env():
        """Tạo một môi trường robot và bọc lại để ghi nhận thống kê episode."""
        env = Robot2REnv(
            reward_config=config.reward_config,
            max_episode_steps=MAX_STEPS,
            randomize_trajectory=config.randomize_trajectory,
        )
        return Monitor(
            env,
            filename=None,
            info_keywords=(
                "pass_index",
                "excel_trial",
                "position_cost",
                "velocity_cost",
                "acceleration_cost",
                "torque_cost",
                "torque_smoothness_cost",
                "velocity_margin_cost",
                "survival_bonus",
                "position_violation",
                "velocity_violation",
            ),
        )

    return VecNormalize(
        DummyVecEnv([_make_env]),
        norm_obs=True,
        norm_reward=config.norm_reward,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=config.gamma,
    )
