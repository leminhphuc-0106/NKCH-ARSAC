"""Entry point huấn luyện Shared SAC cho robot 2R.

Chạy từ thư mục ``model_SAC_original/``:

    python train_residual_sac.py

Toàn bộ logic nằm trong ``src/training/trainer.py``.
"""

from src.training.trainer import main

if __name__ == "__main__":
    main()
