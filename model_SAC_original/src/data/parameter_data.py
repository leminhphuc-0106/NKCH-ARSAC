"""Nạp, lọc, chia tập và chuyển đổi dữ liệu tham số vật lý từ Excel."""

import json

import numpy as np
import pandas as pd

from src.config.path_config import ConfigPath
from src.config.training_config import ConfigTraining

EXCEL_PATH = ConfigPath.EXCEL_PATH
EXCEL_SHEET = ConfigPath.EXCEL_SHEET

SEED = ConfigTraining.SEED
TRAIN_RATIO = ConfigTraining.TRAIN_RATIO
VALIDATION_RATIO = ConfigTraining.VALIDATION_RATIO
SPLIT_DIR = ConfigPath.SPLIT_DIR


def load_pass_parameter_sets(parameter_names, pass_columns):
    """Đọc sheet ``PassingSets`` và chỉ giữ các bộ tham số đạt cả 3 điều kiện PASS.

    Tham số:
        parameter_names: tên 10 tham số vật lý (tương ứng cột ``Value_<name>``).
        pass_columns: danh sách 3 cột cờ PASS cần kiểm tra.

    Trả về:
        pandas.DataFrame đã lọc, sắp xếp theo ``Trial`` và bổ sung các cột
        ``pass_index`` (chỉ số 1..N) và ``source_excel_row`` (dòng gốc trong Excel).
    """
    PARAMETER_NAMES = parameter_names
    PASS_COLUMNS = pass_columns

    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file Excel: {EXCEL_PATH}")

    print("\nĐang nạp Excel...")
    print(f"File: {EXCEL_PATH}")
    print(f"Sheet: {EXCEL_SHEET}")
    df = pd.read_excel(EXCEL_PATH, sheet_name=EXCEL_SHEET)

    # Kiểm tra đủ các cột bắt buộc.
    required_columns = (
        ["Trial"]
        + PASS_COLUMNS
        + [f"Value_{name}" for name in PARAMETER_NAMES]
    )
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "Excel thiếu các cột bắt buộc:\n" + "\n".join(missing_columns)
        )

    # Trial phải là số, không thiếu và không trùng.
    df["Trial"] = pd.to_numeric(df["Trial"], errors="coerce")
    if df["Trial"].isna().any():
        raise ValueError("Excel có Trial bị thiếu hoặc không hợp lệ.")
    if df["Trial"].duplicated().any():
        duplicated = df.loc[
            df["Trial"].duplicated(keep=False), "Trial"
        ].tolist()
        raise ValueError(f"Phát hiện Trial trùng: {duplicated[:20]}")

    # Chuẩn hóa cờ PASS sang dạng số.
    for col in PASS_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Chỉ giữ hàng mà cả 3 cờ PASS đều bằng 1.
    pass_mask = np.ones(len(df), dtype=bool)
    for col in PASS_COLUMNS:
        pass_mask &= (df[col].to_numpy() == 1)
    pass_df = df.loc[pass_mask].copy()

    # Kiểm tra tham số vật lý: hữu hạn và dương.
    parameter_columns = [f"Value_{name}" for name in PARAMETER_NAMES]
    for col in parameter_columns:
        pass_df[col] = pd.to_numeric(pass_df[col], errors="coerce")
    numeric_values = pass_df[parameter_columns].to_numpy(dtype=np.float64)
    finite_mask = np.all(np.isfinite(numeric_values), axis=1)
    positive_mask = np.all(numeric_values > 0.0, axis=1)
    valid_parameter_mask = finite_mask & positive_mask

    invalid_count = int(np.sum(~valid_parameter_mask))
    if invalid_count > 0:
        print(
            f"CẢNH BÁO: loại {invalid_count} dòng PASS do tham số vật lý không hợp lệ."
        )
    pass_df = pass_df.loc[valid_parameter_mask].copy()

    # Sắp xếp theo Trial và tạo chỉ số ổn định.
    pass_df = pass_df.sort_values("Trial").reset_index(drop=False)
    pass_df["pass_index"] = np.arange(len(pass_df)) + 1
    # Dòng pandas 0 ứng với dòng 2 trong Excel (dòng 1 là tiêu đề cột).
    pass_df["source_excel_row"] = pass_df["index"] + 2
    pass_df["Trial"] = pass_df["Trial"].astype(int)

    if len(pass_df) == 0:
        raise RuntimeError("Không có bộ tham số PASS hợp lệ nào.")

    print("\nĐã lọc xong Excel.")
    print(f"Số bộ tham số PASS hợp lệ: {len(pass_df):,}")
    return pass_df


def split_parameter_sets(pass_df):
    """Chia các bộ tham số thành Train/Validation/Test với seed cố định.

    Tỉ lệ mặc định: Train 2/3, Validation 1/6, phần còn lại là Test.
    Hàm kiểm tra chéo để chắc chắn ba tập không trùng nhau và tổng đúng,
    sau đó ghi ``train.csv``, ``validation.csv``, ``test.csv`` và ``split_summary.json``.

    Trả về:
        tuple: ``(train_df, validation_df, test_df)``.
    """
    n_total = len(pass_df)
    indices = np.arange(n_total)
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(indices)

    n_train = int(round(n_total * TRAIN_RATIO))
    n_validation = int(round(n_total * VALIDATION_RATIO))
    n_test = n_total - n_train - n_validation

    train_indices = shuffled[:n_train]
    validation_indices = shuffled[n_train:n_train + n_validation]
    test_indices = shuffled[n_train + n_validation:]

    train_df = pass_df.iloc[train_indices].copy().reset_index(drop=True)
    validation_df = pass_df.iloc[validation_indices].copy().reset_index(drop=True)
    test_df = pass_df.iloc[test_indices].copy().reset_index(drop=True)

    # Kiểm tra ba tập không giao nhau.
    train_trials = set(train_df["Trial"].tolist())
    validation_trials = set(validation_df["Trial"].tolist())
    test_trials = set(test_df["Trial"].tolist())

    if train_trials & validation_trials:
        raise RuntimeError("Phát hiện trùng lặp Train/Validation.")
    if train_trials & test_trials:
        raise RuntimeError("Phát hiện trùng lặp Train/Test.")
    if validation_trials & test_trials:
        raise RuntimeError("Phát hiện trùng lặp Validation/Test.")
    if (
        len(train_trials) + len(validation_trials) + len(test_trials)
        != n_total
    ):
        raise RuntimeError("Kiểm tra tổng số phần tử sau chia tập thất bại.")

    # Lưu thông tin chia tập để có thể tái lập thí nghiệm.
    train_df.to_csv(SPLIT_DIR / "train.csv", index=False)
    validation_df.to_csv(SPLIT_DIR / "validation.csv", index=False)
    test_df.to_csv(SPLIT_DIR / "test.csv", index=False)

    split_summary = {
        "total_pass_sets": n_total,
        "train_count": len(train_df),
        "validation_count": len(validation_df),
        "test_count": len(test_df),
        "seed": SEED,
        "train_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": len(test_df) / n_total,
    }
    with open(SPLIT_DIR / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=4)

    print("\nChia tập dữ liệu:")
    print(f"Tổng       : {n_total:,}")
    print(f"Train      : {len(train_df):,}")
    print(f"Validation : {len(validation_df):,}")
    print(f"Test       : {len(test_df):,}")
    return train_df, validation_df, test_df


def row_to_parameter_set(row, parameter_names=(
    "m1", "m2", "mm2", "R_motor2",
    "l1", "l2", "b1", "b2", "fv1", "fv2",
)):
    """Chuyển một hàng DataFrame thành dict tham số vật lý cho môi trường.

    Giá trị được đọc từ cột ``Value_<name>`` và kiểm tra phải hữu hạn.
    """
    params = {}
    for name in parameter_names:
        column = f"Value_{name}"
        value = float(row[column])
        if not np.isfinite(value):
            raise ValueError(f"Giá trị không hợp lệ ở cột {column}")
        params[name] = value
    return params


def row_to_metadata(row):
    """Trích xuất thông tin định danh của một hàng để ghi log và truy vết."""
    return {
        "pass_index": int(row["pass_index"]),
        "excel_trial": int(row["Trial"]),
        "source_excel_row": int(row["source_excel_row"]),
    }
