"""Menu chọn loại quỹ đạo và nhập tham số cho simulation."""

from src.environment.trajectory.factory import SUPPORTED_TRAJECTORY_TYPES
from src.environment.trajectory.sampling import (
    TRAJECTORY_LABELS,
    TRAJECTORY_PARAMETERS,
    default_options,
    default_period,
    make_fixed_trajectory_spec,
    validate_trajectory_spec,
)


def print_trajectory_menu():
    """In danh sách các loại quỹ đạo khả dụng."""
    print("\n" + "=" * 72)
    print("       CHỌN LOẠI QUỸ ĐẠO")
    print("=" * 72)
    for index, name in enumerate(SUPPORTED_TRAJECTORY_TYPES, 1):
        print(f"[{index}] {TRAJECTORY_LABELS.get(name, name)} ({name})")
    print("\n[0/q] Quay lại / Thoát")
    print("-" * 72)


def select_trajectory_type():
    """Đọc lựa chọn loại quỹ đạo; trả về tên loại hoặc ``None`` nếu thoát."""
    print_trajectory_menu()
    while True:
        choice = input("Chọn loại quỹ đạo: ").strip().lower()
        if choice in ("0", "q", "quit", "exit"):
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(
            SUPPORTED_TRAJECTORY_TYPES
        ):
            return SUPPORTED_TRAJECTORY_TYPES[int(choice) - 1]
        if choice in SUPPORTED_TRAJECTORY_TYPES:
            return choice
        print("Lựa chọn không hợp lệ.")


def _prompt_float(prompt, default):
    """Nhập một số thực, để trống để dùng giá trị mặc định (q để thoát)."""
    while True:
        raw = input(f"{prompt} [mặc định {default:g}]: ").strip().lower()
        if raw == "":
            return float(default)
        if raw in ("q", "quit", "exit"):
            raise KeyboardInterrupt
        try:
            return float(raw)
        except ValueError:
            print("Giá trị không hợp lệ, hãy nhập số.")


def prompt_trajectory_spec(l1, l2):
    """Tương tác chọn loại quỹ đạo, nhập tham số và chu kỳ T.

    Returns:
        dict | None: spec quỹ đạo cố định, hoặc ``None`` nếu người dùng thoát.
    """
    while True:
        trajectory_type = select_trajectory_type()
        if trajectory_type is None:
            return None

        try:
            options = default_options(trajectory_type)
            print(
                f"\nTham số cho {TRAJECTORY_LABELS.get(trajectory_type, trajectory_type)}:"
            )
            for item in TRAJECTORY_PARAMETERS[trajectory_type]:
                name = item["name"]
                unit = item["unit"]
                default_m = options[name]
                if unit == "cm":
                    display_default = default_m * 100.0
                    value = _prompt_float(
                        f"  {item['label']} (cm)", display_default
                    )
                    options[name] = value / 100.0
                else:
                    value = _prompt_float(
                        f"  {item['label']}", default_m
                    )
                    options[name] = value

            period = _prompt_float(
                "  Chu kỳ quỹ đạo T (s)", default_period(trajectory_type)
            )
            spec = make_fixed_trajectory_spec(
                trajectory_type=trajectory_type,
                options=options,
                period=period,
                l1=l1,
                l2=l2,
                validate=True,
            )
            ok, reason, max_ratio = validate_trajectory_spec(
                spec,
                l1=l1,
                l2=l2,
                max_speed_ratio=None,
            )
            if not ok:
                print(f"Quỹ đạo không hợp lệ: {reason}. Hãy thử lại.")
                continue
            if max_ratio > 1.0:
                print(
                    "Cảnh báo: vận tốc tham chiếu đạt "
                    f"{max_ratio:.2f} lần giới hạn DQ_LIMITS."
                )
            print(
                f"Đã chọn: {trajectory_type}, T={spec['period']:.2f} s, "
                f"số bước={spec['steps']}."
            )
            return spec
        except KeyboardInterrupt:
            return None
        except ValueError as exc:
            print(f"Lỗi tham số: {exc}. Hãy chọn lại quỹ đạo.")


def spec_from_cli_options(
    trajectory_type,
    period=None,
    param_overrides=None,
    l1=0.20,
    l2=0.15,
):
    """Tạo spec quỹ đạo từ tham số dòng lệnh (giá trị độ dài tính bằng mét)."""
    if trajectory_type not in SUPPORTED_TRAJECTORY_TYPES:
        raise ValueError(
            f"Loại quỹ đạo không hỗ trợ: {trajectory_type}. "
            f"Chọn một trong {SUPPORTED_TRAJECTORY_TYPES}."
        )
    options = default_options(trajectory_type)
    if param_overrides:
        for item in param_overrides:
            if "=" not in item:
                raise ValueError(
                    f"--param phải có dạng key=value, nhận được: {item!r}"
                )
            key, raw_value = item.split("=", 1)
            key = key.strip()
            if key not in options:
                raise ValueError(
                    f"Tham số '{key}' không thuộc {trajectory_type}. "
                    f"Hợp lệ: {sorted(options)}"
                )
            options[key] = float(raw_value)

    spec = make_fixed_trajectory_spec(
        trajectory_type=trajectory_type,
        options=options,
        period=period,
        l1=l1,
        l2=l2,
        validate=True,
    )
    ok, reason, max_ratio = validate_trajectory_spec(
        spec, l1=l1, l2=l2, max_speed_ratio=None
    )
    if not ok:
        raise ValueError(f"Quỹ đạo không hợp lệ: {reason}")
    if max_ratio > 1.0:
        print(
            "Cảnh báo: vận tốc tham chiếu đạt "
            f"{max_ratio:.2f} lần giới hạn DQ_LIMITS."
        )
    return spec
