"""Module quỹ đạo tham chiếu Descartes cho robot phẳng 2R.

Gói này gom nhiều hình quỹ đạo khác nhau nhưng dùng chung một giao diện:
``get_cartesian_reference(t)`` trả về vị trí/vận tốc/gia tốc Descartes và
``get_reference(t)`` trả về tham chiếu khớp ``(q, dq, ddq)``.

Các quỹ đạo có sẵn:

- ``cartesian_lemniscate``: hình số 8.
- ``cartesian_circle``: hình tròn.
- ``cartesian_line``: đoạn thẳng qua lại.
- ``cartesian_sine``: đường hình sin tuần hoàn.
- ``cartesian_rounded_rectangle``: hình chữ nhật bo góc.
- ``cartesian_triangle``: hình tam giác đều bo góc.
- ``cartesian_spiral``: hình xoắn ốc Archimedes.

Dùng :func:`make_trajectory` để tạo quỹ đạo theo tên, hoặc import trực tiếp
từng lớp nếu cần.
"""

from .base import CartesianTrajectoryBase, inverse_kinematics_2r
from .circle import CartesianCircleTrajectory
from .factory import (
    SUPPORTED_TRAJECTORY_TYPES,
    make_trajectory,
    make_trajectory_from_config,
)
from .sampling import (
    TRAJECTORY_LABELS,
    TRAJECTORY_PARAMETERS,
    build_trajectory_from_spec,
    compute_episode_timing,
    default_options,
    make_fixed_trajectory_spec,
    sample_trajectory_spec,
    summarize_trajectory_spec,
    trajectory_sampling_metadata,
    validate_trajectory_spec,
)
from .lemniscate import CartesianLemniscateTrajectory
from .line import CartesianStraightLineTrajectory
from .rounded_rectangle import CartesianRoundedRectangleTrajectory
from .sine import CartesianSineTrajectory
from .spiral import CartesianSpiralTrajectory
from .triangle import CartesianTriangleTrajectory

__all__ = [
    "CartesianTrajectoryBase",
    "CartesianLemniscateTrajectory",
    "CartesianCircleTrajectory",
    "CartesianStraightLineTrajectory",
    "CartesianRoundedRectangleTrajectory",
    "CartesianTriangleTrajectory",
    "CartesianSineTrajectory",
    "CartesianSpiralTrajectory",
    "SUPPORTED_TRAJECTORY_TYPES",
    "make_trajectory",
    "make_trajectory_from_config",
    "inverse_kinematics_2r",
    "TRAJECTORY_LABELS",
    "TRAJECTORY_PARAMETERS",
    "build_trajectory_from_spec",
    "compute_episode_timing",
    "default_options",
    "make_fixed_trajectory_spec",
    "sample_trajectory_spec",
    "summarize_trajectory_spec",
    "trajectory_sampling_metadata",
    "validate_trajectory_spec",
]
