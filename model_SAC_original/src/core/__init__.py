"""Gói lõi: động lực học robot, quỹ đạo tham chiếu và hàm thưởng."""

from src.core.quintic_trajectory import QuinticTrajectory
from src.core.robot_dynamics import RobotDynamics2R
from src.core.trajectory_reward import TrajectoryTrackingReward

__all__ = [
    "RobotDynamics2R",
    "QuinticTrajectory",
    "TrajectoryTrackingReward",
]
