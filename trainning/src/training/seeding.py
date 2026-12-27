"""Thiết lập seed cho Python, NumPy và PyTorch."""

import random

import numpy as np
import torch


def set_global_seed(seed):
    """Đặt seed cho Python, NumPy và PyTorch để tăng khả năng tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
