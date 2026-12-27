"""Điểm vào huấn luyện robot 2R (toàn bộ logic nằm trong ``src.training``)."""

import argparse
import sys
from dataclasses import replace

# Bảo đảm in được tiếng Việt trên console Windows.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.config.train_config import CONFIG
from src.training.pipeline import main


def build_parser():
    """Tạo parser cho các tùy chọn bật/tắt Adaptive Reward."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--adaptive",
        dest="adaptive",
        action="store_true",
        help="Bật Adaptive Reward (PPO Actor-Critic LSTM).",
    )
    mode.add_argument(
        "--no-adaptive",
        dest="adaptive",
        action="store_false",
        help="Tắt Adaptive Reward (SAC thông thường).",
    )
    parser.set_defaults(adaptive=None)
    return parser


def run(argv=None):
    """Đọc tùy chọn dòng lệnh, ghi đè cấu hình nếu cần rồi chạy pipeline."""
    args = build_parser().parse_args(argv)
    config = CONFIG
    if args.adaptive is not None:
        config = replace(
            CONFIG,
            adaptive_reward_enabled=bool(args.adaptive),
        )
    main(config)


if __name__ == "__main__":
    run()
