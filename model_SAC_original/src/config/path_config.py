"""Quản lý toàn bộ đường dẫn vào/ra của một lần chạy huấn luyện."""

from datetime import datetime
from pathlib import Path


class ConfigPath:
    """Tập trung các đường dẫn dữ liệu, thư mục kết quả và thư mục con.

    Mỗi lần chạy tạo một thư mục ``results/SHARED_SAC_DR/run_<timestamp>`` riêng,
    bên trong gồm các thư mục con cho checkpoint, best model, split, evaluation, logs.
    """

    # Thư mục gốc ``model_SAC_original/``.
    BASE_DIR = Path(__file__).resolve().parent.parent.parent

    # File Excel chứa các bộ tham số đã PASS kiểm tra CLF.
    EXCEL_PATH = BASE_DIR / "randomization_CLF_results.xlsx"
    EXCEL_SHEET = "PassingSets"

    # Thư mục gốc chứa kết quả của mọi lần chạy.
    RESULT_ROOT = BASE_DIR / "results" / "SHARED_SAC_DR"

    # Mã định danh duy nhất theo thời điểm khởi động.
    RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
    RUN_DIR = RESULT_ROOT / f"run_{RUN_ID}"

    # Các thư mục con của một lần chạy.
    CHECKPOINT_DIR = RUN_DIR / "checkpoints"
    BEST_DIR = RUN_DIR / "best_model"
    SPLIT_DIR = RUN_DIR / "splits"
    EVALUATION_DIR = RUN_DIR / "evaluation"
    LOG_DIR = RUN_DIR / "logs"

    @classmethod
    def create_directories(cls):
        """Tạo toàn bộ thư mục đầu ra nếu chưa tồn tại."""
        directories = [
            cls.RUN_DIR,
            cls.CHECKPOINT_DIR,
            cls.BEST_DIR,
            cls.SPLIT_DIR,
            cls.EVALUATION_DIR,
            cls.LOG_DIR,
        ]
        for folder in directories:
            folder.mkdir(parents=True, exist_ok=True)
