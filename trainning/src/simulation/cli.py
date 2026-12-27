"""Giao diện dòng lệnh: chọn mô hình đã huấn luyện và chạy mô phỏng.

Cách dùng::

    python simulate_residual.py                 # chọn mô hình, quỹ đạo và chạy tới khi nhấn q
    python simulate_residual.py --list          # liệt kê mô hình rồi thoát
    python simulate_residual.py --model <path>  # chạy trực tiếp một file .zip
    python simulate_residual.py --headless      # chạy 1 episode, lưu kết quả, không hiện animation
    python simulate_residual.py --trajectory cartesian_circle --period 8.0 --param radius=0.05

Script tự tìm các file ``.zip`` dưới ``results/``, ghép mỗi mô hình với đúng
file thống kê ``VecNormalize`` của lần huấn luyện đó, kiểm tra số chiều
quan sát/hành động (14/2 của môi trường hiện tại), cho phép chọn loại quỹ đạo
và tham số, rồi chạy simulation. Ở chế độ tương tác, chương trình chạy lặp lại
các episode cho đến khi người dùng nhấn ``q`` trên cửa sổ đồ thị.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Bảo đảm in được tiếng Việt trên console Windows (giữ như bản cũ).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.config.env_config import NOMINAL_PARAMETERS, TRAJECTORY_TYPE
from src.environment.trajectory.sampling import make_fixed_trajectory_spec
from src.simulation.discovery import (
    BASE_DIR,
    RESULTS_DIR,
    build_record,
    discover_models,
    print_menu,
    select_model,
)
from src.simulation.runner import build_reference, run_simulation

DEFAULT_OUTPUT_ROOT = RESULTS_DIR / "simulations"


def build_parser():
    """Tạo ``argparse`` parser cho script mô phỏng."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Chạy 1 episode, lưu kết quả, không hiện animation.",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="Liệt kê mô hình hợp lệ rồi thoát.",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Đường dẫn file .zip cần chạy trực tiếp.",
    )
    parser.add_argument(
        "--trajectory", type=str, default=None,
        help="Loại quỹ đạo (mặc định hỏi tương tác, hoặc quỹ đạo mặc định khi headless).",
    )
    parser.add_argument(
        "--period", type=float, default=None,
        help="Chu kỳ quỹ đạo T (s); tự cắt theo max_episode_steps nếu quá dài.",
    )
    parser.add_argument(
        "--param", action="append", default=None,
        help="Ghi đè tham số quỹ đạo dạng key=value (đơn vị mét), lặp nhiều lần.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Thư mục lưu kết quả mô phỏng.",
    )
    return parser


def _resolve_trajectory_spec(args):
    """Xác định spec quỹ đạo từ CLI hoặc hỏi người dùng tương tác."""
    l1 = float(NOMINAL_PARAMETERS["l1"])
    l2 = float(NOMINAL_PARAMETERS["l2"])
    has_cli_spec = (
        args.trajectory is not None
        or args.period is not None
        or args.param is not None
    )

    if has_cli_spec:
        from src.simulation.trajectory_prompt import spec_from_cli_options

        trajectory_type = args.trajectory or TRAJECTORY_TYPE
        return spec_from_cli_options(
            trajectory_type=trajectory_type,
            period=args.period,
            param_overrides=args.param,
            l1=l1,
            l2=l2,
        )

    if args.headless:
        return make_fixed_trajectory_spec(
            trajectory_type=TRAJECTORY_TYPE,
            period=None,
            l1=l1,
            l2=l2,
            validate=True,
        )

    from src.simulation.trajectory_prompt import prompt_trajectory_spec

    return prompt_trajectory_spec(l1=l1, l2=l2)


def main(argv=None):
    """Điểm vào CLI: chọn mô hình, quỹ đạo, chạy mô phỏng và lưu kết quả."""
    args = build_parser().parse_args(argv)

    if args.headless:
        import matplotlib
        matplotlib.use("Agg")

    # Import muộn để backend của matplotlib được đặt trước khi nạp pyplot.
    from src.simulation.plotting import print_summary, save_outputs

    records, skipped = discover_models()

    if args.list:
        if not records:
            print(f"Không tìm thấy mô hình SB3 hợp lệ trong: {RESULTS_DIR}")
        else:
            print_menu(records)
        print(f"\nHợp lệ: {len(records)}; bỏ qua: {len(skipped)}")
        for path, reason in skipped:
            print(f"  [SKIP] {path}: {reason}")
        return

    if not records and args.model is None:
        raise RuntimeError(
            f"Không tìm thấy mô hình SB3 14-D/2-action hợp lệ trong {RESULTS_DIR}. "
            "Hãy huấn luyện trước bằng train_residual.py."
        )

    if args.model is not None:
        desired = Path(args.model)
        if not desired.is_absolute():
            desired = (BASE_DIR / desired).resolve()
        record = next(
            (x for x in records if x.model_path == desired.resolve()),
            None,
        )
        if record is None:
            record, reason = build_record(desired)
            if record is None:
                raise RuntimeError(
                    f"Không tải được mô hình đã chọn: {desired}\nLý do: {reason}"
                )
    else:
        record = select_model(records)
        if record is None:
            print("Đã thoát.")
            return

    mode = "Adaptive" if record.adaptive_reward else "Non-Adaptive"
    print("\nMô hình được chọn:")
    print(f"  {record.name}")
    print(f"  Chế độ      : {mode}")
    print(f"  File        : {record.model_path}")
    print(f"  VecNormalize: {record.vec_path}")
    print(f"  Timesteps   : {record.steps:,}")
    print(f"  Algorithm   : {record.algorithm}")
    print(f"  Reward      : {record.reward_config.name}")

    interactive_loop = (
        not args.headless
        and args.trajectory is None
        and args.period is None
        and args.param is None
    )

    while True:
        trajectory_spec = _resolve_trajectory_spec(args)
        if trajectory_spec is None:
            print("Đã thoát.")
            return

        print(
            f"\nQuỹ đạo: {trajectory_spec['trajectory_type']} | "
            f"T={trajectory_spec['period']:.2f} s | "
            f"số bước={trajectory_spec['steps']}"
        )

        if args.headless:
            df, summary = run_simulation(
                record, trajectory_spec=trajectory_spec
            )
            _, ref_x, ref_y = build_reference(
                record, trajectory_spec=trajectory_spec
            )
        else:
            from src.simulation.interactive import (
                run_interactive_simulation,
            )

            df, summary, ref_x, ref_y = run_interactive_simulation(
                record, trajectory_spec=trajectory_spec
            )

        if args.output_dir is not None:
            out = args.output_dir
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if record.adaptive_reward:
                alpha = record.adaptive_alpha or 0.0
                suffix = f"_adap_alpha{alpha:g}"
            else:
                suffix = ""
            trajectory = trajectory_spec["trajectory_type"].removeprefix(
                "cartesian_"
            )
            out = (
                DEFAULT_OUTPUT_ROOT
                / trajectory
                / f"{record.safe_id}{suffix}_{stamp}"
            )
        if out.exists() and any(out.iterdir()):
            # Tránh ghi đè thư mục đã có dữ liệu; thêm hậu tố thời gian nếu trùng.
            out = out.with_name(
                out.name + "_" + datetime.now().strftime("%f")
            )

        save_outputs(
            record,
            df,
            summary,
            ref_x,
            ref_y,
            out,
            trajectory_spec=trajectory_spec,
        )
        (out / "trajectory_spec.json").write_text(
            json.dumps(trajectory_spec, indent=2), encoding="utf-8"
        )
        print_summary(summary)
        print(f"Đã lưu dữ liệu và đồ thị vào: {out}")

        if not interactive_loop:
            break
        print("\nChọn quỹ đạo khác (nhấn q để thoát).")
