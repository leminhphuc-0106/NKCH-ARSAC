"""Factory tạo quỹ đạo theo tên loại."""

from src.config.env_config import (
    CIRCLE_RADIUS_CM,
    CIRCLE_XC_CM,
    CIRCLE_YC_CM,
    LEMNISCATE_A_CM,
    LEMNISCATE_B_CM,
    LEMNISCATE_YC_CM,
    LINE_X0_CM,
    LINE_X1_CM,
    LINE_Y0_CM,
    LINE_Y1_CM,
    ROUNDED_RECT_HALF_HEIGHT_CM,
    ROUNDED_RECT_HALF_WIDTH_CM,
    ROUNDED_RECT_RADIUS_CM,
    ROUNDED_RECT_XC_CM,
    ROUNDED_RECT_YC_CM,
    SINE_AX_CM,
    SINE_AY_CM,
    SINE_WAVES,
    SINE_XC_CM,
    SINE_YC_CM,
    SPIRAL_R0_CM,
    SPIRAL_R1_CM,
    SPIRAL_TURNS,
    SPIRAL_XC_CM,
    SPIRAL_YC_CM,
    TRAJECTORY_TYPE,
    TRIANGLE_CORNER_RADIUS_CM,
    TRIANGLE_SIDE_CM,
    TRIANGLE_XC_CM,
    TRIANGLE_YC_CM,
)

from .circle import CartesianCircleTrajectory
from .lemniscate import CartesianLemniscateTrajectory
from .line import CartesianStraightLineTrajectory
from .rounded_rectangle import CartesianRoundedRectangleTrajectory
from .sine import CartesianSineTrajectory
from .spiral import CartesianSpiralTrajectory
from .triangle import CartesianTriangleTrajectory


SUPPORTED_TRAJECTORY_TYPES = (
    "cartesian_lemniscate",
    "cartesian_circle",
    "cartesian_line",
    "cartesian_sine",
    "cartesian_rounded_rectangle",
    "cartesian_triangle",
    "cartesian_spiral",
)


def make_trajectory(trajectory_type, l1, l2, period, options=None):
    """Tạo đối tượng quỹ đạo tương ứng với ``trajectory_type``.

    Args:
        trajectory_type: một trong ``SUPPORTED_TRAJECTORY_TYPES``.
        l1, l2: chiều dài hai khâu (m).
        period: chu kỳ quỹ đạo (s).
        options: dict tùy chọn. Có thể chứa ``elbow`` và các tham số hình học
            (đơn vị mét cho độ dài) ghi đè giá trị mặc định trong env_config.

    Returns:
        CartesianTrajectoryBase: đối tượng quỹ đạo đã cấu hình.

    Raises:
        ValueError: nếu ``trajectory_type`` không được hỗ trợ.
    """
    options = dict(options or {})
    elbow = str(options.get("elbow", "up"))
    common = {"period": period, "l1": l1, "l2": l2, "elbow": elbow}

    if trajectory_type == "cartesian_lemniscate":
        return CartesianLemniscateTrajectory(
            a=float(options.get("a", LEMNISCATE_A_CM / 100.0)),
            b=float(options.get("b", LEMNISCATE_B_CM / 100.0)),
            y_c=float(options.get("y_c", LEMNISCATE_YC_CM / 100.0)),
            **common,
        )

    if trajectory_type == "cartesian_circle":
        return CartesianCircleTrajectory(
            radius=float(options.get("radius", CIRCLE_RADIUS_CM / 100.0)),
            x_c=float(options.get("x_c", CIRCLE_XC_CM / 100.0)),
            y_c=float(options.get("y_c", CIRCLE_YC_CM / 100.0)),
            **common,
        )

    if trajectory_type == "cartesian_line":
        return CartesianStraightLineTrajectory(
            x0=float(options.get("x0", LINE_X0_CM / 100.0)),
            y0=float(options.get("y0", LINE_Y0_CM / 100.0)),
            x1=float(options.get("x1", LINE_X1_CM / 100.0)),
            y1=float(options.get("y1", LINE_Y1_CM / 100.0)),
            **common,
        )

    if trajectory_type == "cartesian_sine":
        return CartesianSineTrajectory(
            a_x=float(options.get("a_x", SINE_AX_CM / 100.0)),
            a_y=float(options.get("a_y", SINE_AY_CM / 100.0)),
            waves=float(options.get("waves", SINE_WAVES)),
            x_c=float(options.get("x_c", SINE_XC_CM / 100.0)),
            y_c=float(options.get("y_c", SINE_YC_CM / 100.0)),
            **common,
        )

    if trajectory_type == "cartesian_rounded_rectangle":
        return CartesianRoundedRectangleTrajectory(
            half_width=float(
                options.get("half_width", ROUNDED_RECT_HALF_WIDTH_CM / 100.0)
            ),
            half_height=float(
                options.get("half_height", ROUNDED_RECT_HALF_HEIGHT_CM / 100.0)
            ),
            corner_radius=float(
                options.get("corner_radius", ROUNDED_RECT_RADIUS_CM / 100.0)
            ),
            x_c=float(options.get("x_c", ROUNDED_RECT_XC_CM / 100.0)),
            y_c=float(options.get("y_c", ROUNDED_RECT_YC_CM / 100.0)),
            **common,
        )

    if trajectory_type == "cartesian_triangle":
        return CartesianTriangleTrajectory(
            side_length=float(
                options.get("side_length", TRIANGLE_SIDE_CM / 100.0)
            ),
            corner_radius=float(
                options.get(
                    "corner_radius", TRIANGLE_CORNER_RADIUS_CM / 100.0
                )
            ),
            x_c=float(options.get("x_c", TRIANGLE_XC_CM / 100.0)),
            y_c=float(options.get("y_c", TRIANGLE_YC_CM / 100.0)),
            **common,
        )

    if trajectory_type == "cartesian_spiral":
        return CartesianSpiralTrajectory(
            r0=float(options.get("r0", SPIRAL_R0_CM / 100.0)),
            r1=float(options.get("r1", SPIRAL_R1_CM / 100.0)),
            turns=float(options.get("turns", SPIRAL_TURNS)),
            x_c=float(options.get("x_c", SPIRAL_XC_CM / 100.0)),
            y_c=float(options.get("y_c", SPIRAL_YC_CM / 100.0)),
            **common,
        )

    raise ValueError(
        f"Unknown trajectory type {trajectory_type!r}; "
        f"expected one of {SUPPORTED_TRAJECTORY_TYPES}."
    )


def make_trajectory_from_config(
    l1, l2, period, elbow="up", trajectory_type=None
):
    """Tạo quỹ đạo từ ``TRAJECTORY_TYPE`` và hình học trong env_config.

    Đây là điểm vào duy nhất để cả môi trường huấn luyện và công cụ kiểm tra
    dựng cùng một quỹ đạo, tránh lệch cấu hình giữa hai nơi.

    Args:
        l1, l2: chiều dài hai khâu (m).
        period: chu kỳ quỹ đạo (s).
        elbow: nhánh nghiệm động học nghịch.
        trajectory_type: ghi đè loại quỹ đạo; mặc định dùng ``TRAJECTORY_TYPE``.

    Returns:
        CartesianTrajectoryBase: đối tượng quỹ đạo theo cấu hình.
    """
    name = TRAJECTORY_TYPE if trajectory_type is None else trajectory_type
    options = {"elbow": elbow}

    if name == "cartesian_lemniscate":
        options.update(
            {
                "a": LEMNISCATE_A_CM / 100.0,
                "b": LEMNISCATE_B_CM / 100.0,
                "y_c": LEMNISCATE_YC_CM / 100.0,
            }
        )
    elif name == "cartesian_circle":
        options.update(
            {
                "radius": CIRCLE_RADIUS_CM / 100.0,
                "x_c": CIRCLE_XC_CM / 100.0,
                "y_c": CIRCLE_YC_CM / 100.0,
            }
        )
    elif name == "cartesian_line":
        options.update(
            {
                "x0": LINE_X0_CM / 100.0,
                "y0": LINE_Y0_CM / 100.0,
                "x1": LINE_X1_CM / 100.0,
                "y1": LINE_Y1_CM / 100.0,
            }
        )
    elif name == "cartesian_sine":
        options.update(
            {
                "a_x": SINE_AX_CM / 100.0,
                "a_y": SINE_AY_CM / 100.0,
                "waves": SINE_WAVES,
                "x_c": SINE_XC_CM / 100.0,
                "y_c": SINE_YC_CM / 100.0,
            }
        )
    elif name == "cartesian_rounded_rectangle":
        options.update(
            {
                "half_width": ROUNDED_RECT_HALF_WIDTH_CM / 100.0,
                "half_height": ROUNDED_RECT_HALF_HEIGHT_CM / 100.0,
                "corner_radius": ROUNDED_RECT_RADIUS_CM / 100.0,
                "x_c": ROUNDED_RECT_XC_CM / 100.0,
                "y_c": ROUNDED_RECT_YC_CM / 100.0,
            }
        )
    elif name == "cartesian_triangle":
        options.update(
            {
                "side_length": TRIANGLE_SIDE_CM / 100.0,
                "corner_radius": TRIANGLE_CORNER_RADIUS_CM / 100.0,
                "x_c": TRIANGLE_XC_CM / 100.0,
                "y_c": TRIANGLE_YC_CM / 100.0,
            }
        )
    elif name == "cartesian_spiral":
        options.update(
            {
                "r0": SPIRAL_R0_CM / 100.0,
                "r1": SPIRAL_R1_CM / 100.0,
                "turns": SPIRAL_TURNS,
                "x_c": SPIRAL_XC_CM / 100.0,
                "y_c": SPIRAL_YC_CM / 100.0,
            }
        )

    return make_trajectory(name, l1=l1, l2=l2, period=period, options=options)
