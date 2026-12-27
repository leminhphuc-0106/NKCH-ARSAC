"""Tạo hàng dữ liệu cho bộ tham số vật lý danh định."""

from src.config.env_config import NOMINAL_PARAMETERS, PARAMETER_NAMES


def nominal_parameter_row():
    """Hàng tham số danh định lấy trực tiếp từ NOMINAL_PARAMETERS.

    Metadata đặt bằng -1 vì mô hình danh định cố định không gắn với
    tập PASS hoặc Trial Excel nào.
    """
    row = {
        "Trial": -1,
        "pass_index": -1,
        "source_excel_row": -1,
    }
    for name in PARAMETER_NAMES:
        row[f"Value_{name}"] = float(NOMINAL_PARAMETERS[name])
    return row
