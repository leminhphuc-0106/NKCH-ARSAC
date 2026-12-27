"""Xây dựng và kiểm tra bộ thông số vật lý của robot 2R."""

import numpy as np

from src.config.env_config import (
    AIR_DENSITY,
    GRAVITY,
    NOMINAL_PARAMETERS,
    PARAMETER_NAMES,
)


def build_robot_parameters(parameter_set=None):
    """Trả về dict thông số vật lý đầy đủ, đã kiểm tra tính hợp lệ.

    Nhận vào một tập tham số thô (hoặc ``None`` để dùng bộ danh định), kiểm tra
    tất cả giá trị hữu hạn và dương, rồi bổ sung các đại lượng dẫn xuất cần cho
    động lực học.

    Args:
        parameter_set: dict chứa các khóa trong ``PARAMETER_NAMES`` hoặc ``None``.

    Returns:
        dict: bản sao đầy đủ các thông số kèm các giá trị dẫn xuất.

    Raises:
        ValueError: khi thiếu khóa, giá trị không hữu hạn hoặc không dương.
    """
    if parameter_set is None:
        p = NOMINAL_PARAMETERS.copy()
    else:
        missing = [name for name in PARAMETER_NAMES if name not in parameter_set]
        if missing:
            raise ValueError(f"Missing physical parameters: {missing}")
        p = {name: float(parameter_set[name]) for name in PARAMETER_NAMES}

    # Kiểm tra từng thông số phải là số thực hữu hạn và dương.
    for name in PARAMETER_NAMES:
        value = p[name]
        if not np.isfinite(value):
            raise ValueError(f"Non-finite parameter: {name}={value}")
        if value <= 0.0:
            raise ValueError(f"Parameter must be positive: {name}={value}")

    # Không có tải ở đầu cuối: khối lượng/mô-men quán tính tải đặt bằng 0.
    p["mL"] = 0.0
    p["IL"] = 0.0
    p["g"] = GRAVITY
    p["rho"] = AIR_DENSITY
    # Vị trí khối tâm mỗi thanh nằm ở chính giữa thanh.
    p["lc1"] = p["l1"] / 2.0
    p["lc2"] = p["l2"] / 2.0

    # Mô-men quán tính thanh chữ nhật m·(L²+b²)/12 quanh khối tâm.
    p["I1"] = p["m1"] * (p["l1"] ** 2 + p["b1"] ** 2) / 12.0
    p["I2"] = p["m2"] * (p["l2"] ** 2 + p["b2"] ** 2) / 12.0
    # Mô-men quán tính của rô-to động cơ khớp 2 quy về trục khớp.
    p["Im2"] = 0.5 * p["mm2"] * p["R_motor2"] ** 2
    return p
