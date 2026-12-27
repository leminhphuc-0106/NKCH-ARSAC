"""Môi trường robot 2R, động lực học, quỹ đạo và hàm thưởng.

Gói này gom lại API công khai trước đây nằm trong ``robot_2r_env.py`` để
các script và test chỉ cần ``from src.environment import ...``.
"""

from src.environment.dynamics import RobotDynamics2R
from src.environment.parameters import build_robot_parameters
from src.environment.reward import RewardConfig, TrajectoryTrackingReward
from src.environment.robot_env import Robot2REnv
from src.environment.trajectory import (
    SUPPORTED_TRAJECTORY_TYPES,
    CartesianCircleTrajectory,
    CartesianLemniscateTrajectory,
    CartesianRoundedRectangleTrajectory,
    CartesianSineTrajectory,
    CartesianSpiralTrajectory,
    CartesianStraightLineTrajectory,
    CartesianTrajectoryBase,
    CartesianTriangleTrajectory,
    TRAJECTORY_LABELS,
    TRAJECTORY_PARAMETERS,
    build_trajectory_from_spec,
    compute_episode_timing,
    default_options,
    inverse_kinematics_2r,
    make_fixed_trajectory_spec,
    make_trajectory,
    make_trajectory_from_config,
    sample_trajectory_spec,
    summarize_trajectory_spec,
    trajectory_sampling_metadata,
    validate_trajectory_spec,
)

__all__ = [
    "RobotDynamics2R",
    "build_robot_parameters",
    "RewardConfig",
    "TrajectoryTrackingReward",
    "Robot2REnv",
    "CartesianTrajectoryBase",
    "CartesianLemniscateTrajectory",
    "CartesianCircleTrajectory",
    "CartesianStraightLineTrajectory",
    "CartesianRoundedRectangleTrajectory",
    "CartesianTriangleTrajectory",
    "CartesianSineTrajectory",
    "CartesianSpiralTrajectory",
    "SUPPORTED_TRAJECTORY_TYPES",
    "TRAJECTORY_LABELS",
    "TRAJECTORY_PARAMETERS",
    "build_trajectory_from_spec",
    "compute_episode_timing",
    "default_options",
    "make_fixed_trajectory_spec",
    "make_trajectory",
    "make_trajectory_from_config",
    "sample_trajectory_spec",
    "summarize_trajectory_spec",
    "trajectory_sampling_metadata",
    "validate_trajectory_spec",
    "inverse_kinematics_2r",
]
