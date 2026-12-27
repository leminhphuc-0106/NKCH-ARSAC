"""Đường dẫn thư mục dự án và kết quả dùng cho mô phỏng."""

from pathlib import Path


# Thư mục dự án (``trainning``). File này nằm ở
# ``trainning/src/simulation/paths.py`` nên parents[2] là ``trainning``.
BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results"
