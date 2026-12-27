"""Lấy mẫu quỹ đạo ngẫu nhiên cho huấn luyện và tạo quỹ đạo cố định.

Module này là nguồn thông tin duy nhất cho:
- Danh sách loại quỹ đạo và tham số mặc định (dùng chung cho train/simulation).
- Lấy mẫu loại quỹ đạo + tham số + chu kỳ theo từng episode.
- Kiểm tra tính tương thích giữa thời gian quỹ đạo ``T``, bước thời gian
  ``DT`` và giới hạn ``max_episode_steps``.
- Kiểm tra tham chiếu động học nghịch nằm trong vùng với tới/giới hạn khớp.
"""

TRAINING_TRAJECTORY_TYPES = (
    "cartesian_line",
    "cartesian_circle",
    "cartesian_lemniscate",
    "cartesian_rounded_rectangle"
)


import numpy as np

from src.config.env_config import (
    CIRCLE_RADIUS_CM,
    CIRCLE_XC_CM,
    CIRCLE_YC_CM,
    DQ_LIMITS,
    DT,
    LEMNISCATE_A_CM,
    LEMNISCATE_B_CM,
    LEMNISCATE_YC_CM,
    LINE_X0_CM,
    LINE_X1_CM,
    LINE_Y0_CM,
    LINE_Y1_CM,
    MAX_STEPS,
    ROUNDED_RECT_HALF_HEIGHT_CM,
    ROUNDED_RECT_HALF_WIDTH_CM,
    ROUNDED_RECT_RADIUS_CM,
    ROUNDED_RECT_XC_CM,
    ROUNDED_RECT_YC_CM,
    SINE_AX_CM,
    SINE_AY_CM,
    SINE_WAVES,
    SINE_XC_CM,
    SINE_YC_CM,
    SPIRAL_R0_CM,
    SPIRAL_R1_CM,
    SPIRAL_TURNS,
    SPIRAL_XC_CM,
    SPIRAL_YC_CM,
    TRAJECTORY_PERIOD,
    TRAJECTORY_TYPE,
    TRIANGLE_CORNER_RADIUS_CM,
    TRIANGLE_SIDE_CM,
    TRIANGLE_XC_CM,
    TRIANGLE_YC_CM,
)

from .factory import SUPPORTED_TRAJECTORY_TYPES, make_trajectory


# Nhãn tiếng Việt hiển thị trong menu simulation/log.
TRAJECTORY_LABELS = {
    "cartesian_lemniscate": "Hình số 8 (lemniscate)",
    "cartesian_circle": "Đường tròn",
    "cartesian_line": "Đoạn thẳng qua lại",
    "cartesian_sine": "Đường hình sin",
    "cartesian_rounded_rectangle": "Hình chữ nhật bo góc",
    "cartesian_triangle": "Hình tam giác đều bo góc",
    "cartesian_spiral": "Hình xoắn ốc",
}


# Khoảng chu kỳ quỹ đạo (s) dùng khi lấy mẫu ngẫu nhiên theo từng loại.
# Mọi chu kỳ sau khi làm tròn theo DT đều bị chặn bởi max_episode_steps.
TRAJECTORY_PERIOD_RANGES = {
    "cartesian_lemniscate": (6.0, 10.0),
    "cartesian_circle": (5.0, 10.0),
    "cartesian_line": (4.0, 8.0),
    "cartesian_sine": (5.0, 10.0),
    "cartesian_rounded_rectangle": (6.0, 10.0),
    "cartesian_triangle": (6.0, 10.0),
    "cartesian_spiral": (6.0, 10.0),
}


# Metadata tham số hiển thị cho từng loại quỹ đạo. Giá trị độ dài lưu nội bộ
# bằng mét; ``unit="cm"`` nghĩa là khi nhập/xuất trên giao diện dùng centimet.
TRAJECTORY_PARAMETERS = {
    "cartesian_lemniscate": [
        {"name": "a", "label": "Biên độ a (trục x)", "unit": "cm", "default": LEMNISCATE_A_CM / 100.0},
        {"name": "b", "label": "Biên độ b (trục y)", "unit": "cm", "default": LEMNISCATE_B_CM / 100.0},
        {"name": "y_c", "label": "Tâm y_c", "unit": "cm", "default": LEMNISCATE_YC_CM / 100.0},
    ],
    "cartesian_circle": [
        {"name": "radius", "label": "Bán kính", "unit": "cm", "default": CIRCLE_RADIUS_CM / 100.0},
        {"name": "x_c", "label": "Tâm x_c", "unit": "cm", "default": CIRCLE_XC_CM / 100.0},
        {"name": "y_c", "label": "Tâm y_c", "unit": "cm", "default": CIRCLE_YC_CM / 100.0},
    ],
    "cartesian_line": [
        {"name": "x0", "label": "Đầu x0", "unit": "cm", "default": LINE_X0_CM / 100.0},
        {"name": "y0", "label": "Đầu y0", "unit": "cm", "default": LINE_Y0_CM / 100.0},
        {"name": "x1", "label": "Cuối x1", "unit": "cm", "default": LINE_X1_CM / 100.0},
        {"name": "y1", "label": "Cuối y1", "unit": "cm", "default": LINE_Y1_CM / 100.0},
    ],
    "cartesian_sine": [
        {"name": "a_x", "label": "Biên độ theo trục x", "unit": "cm", "default": SINE_AX_CM / 100.0},
        {"name": "a_y", "label": "Biên độ theo trục y", "unit": "cm", "default": SINE_AY_CM / 100.0},
        {"name": "waves", "label": "Số chu kỳ sin (sóng)", "unit": "", "default": float(SINE_WAVES)},
        {"name": "x_c", "label": "Tâm x_c", "unit": "cm", "default": SINE_XC_CM / 100.0},
        {"name": "y_c", "label": "Tâm y_c", "unit": "cm", "default": SINE_YC_CM / 100.0},
    ],
    "cartesian_rounded_rectangle": [
        {"name": "half_width", "label": "Nửa chiều rộng", "unit": "cm", "default": ROUNDED_RECT_HALF_WIDTH_CM / 100.0},
        {"name": "half_height", "label": "Nửa chiều cao", "unit": "cm", "default": ROUNDED_RECT_HALF_HEIGHT_CM / 100.0},
        {"name": "corner_radius", "label": "Bán kính bo góc", "unit": "cm", "default": ROUNDED_RECT_RADIUS_CM / 100.0},
        {"name": "x_c", "label": "Tâm x_c", "unit": "cm", "default": ROUNDED_RECT_XC_CM / 100.0},
        {"name": "y_c", "label": "Tâm y_c", "unit": "cm", "default": ROUNDED_RECT_YC_CM / 100.0},
    ],
    "cartesian_triangle": [
        {"name": "side_length", "label": "Độ dài cạnh tam giác", "unit": "cm", "default": TRIANGLE_SIDE_CM / 100.0},
        {"name": "corner_radius", "label": "Bán kính bo góc", "unit": "cm", "default": TRIANGLE_CORNER_RADIUS_CM / 100.0},
        {"name": "x_c", "label": "Tâm x_c", "unit": "cm", "default": TRIANGLE_XC_CM / 100.0},
        {"name": "y_c", "label": "Tâm y_c", "unit": "cm", "default": TRIANGLE_YC_CM / 100.0},
    ],
    "cartesian_spiral": [
        {"name": "r0", "label": "Bán kính trong r0", "unit": "cm", "default": SPIRAL_R0_CM / 100.0},
        {"name": "r1", "label": "Bán kính ngoài r1", "unit": "cm", "default": SPIRAL_R1_CM / 100.0},
        {"name": "turns", "label": "Số vòng xoắn", "unit": "", "default": float(SPIRAL_TURNS)},
        {"name": "x_c", "label": "Tâm x_c", "unit": "cm", "default": SPIRAL_XC_CM / 100.0},
        {"name": "y_c", "label": "Tâm y_c", "unit": "cm", "default": SPIRAL_YC_CM / 100.0},
    ],
}


def default_options(trajectory_type):
    """Trả về dict tham số hình học mặc định (mét) của một loại quỹ đạo."""
    if trajectory_type not in TRAJECTORY_PARAMETERS:
        raise ValueError(
            f"Unknown trajectory type {trajectory_type!r}; "
            f"expected one of {SUPPORTED_TRAJECTORY_TYPES}."
        )
    return {
        item["name"]: float(item["default"])
        for item in TRAJECTORY_PARAMETERS[trajectory_type]
    }


def default_period(trajectory_type):
    """Chu kỳ mặc định (s) của loại quỹ đạo, không vượt quá 10 s hiện có."""
    lo, hi = TRAJECTORY_PERIOD_RANGES.get(trajectory_type, (2.0, 10.0))
    return float(np.clip(TRAJECTORY_PERIOD, lo, hi))


def compute_episode_timing(
    requested_period,
    dt=DT,
    max_episode_steps=MAX_STEPS,
    cycles=1,
    min_steps=10,
):
    """Quy đổi thời gian quỹ đạo T sang số bước nguyên tương thích với DT.

    Điều kiện tương thích: ``duration = steps * dt`` và
    ``period = duration / cycles``. Số bước luôn bị chặn trong
    ``[min_steps, max_episode_steps]`` để episode không kéo dài quá mức.

    Returns:
        tuple: ``(period, duration, steps)``.
    """
    dt = float(dt)
    cycles = int(cycles)
    max_episode_steps = int(max_episode_steps)
    if dt <= 0.0:
        raise ValueError("DT must be positive.")
    if cycles <= 0:
        raise ValueError("cycles must be positive.")
    if max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be positive.")
    if requested_period <= 0.0:
        raise ValueError("Trajectory period must be positive.")

    steps = int(round(float(requested_period) * cycles / dt))
    steps = max(int(min_steps), min(steps, max_episode_steps))
    duration = steps * dt
    period = duration / cycles

    # Bảo đảm bất biến T = steps * dt / cycles sau khi làm tròn.
    if not np.isclose(period * cycles, duration, atol=1e-12):
        raise RuntimeError("Inconsistent trajectory timing.")
    return float(period), float(duration), int(steps)


def _normalize_options(trajectory_type, options=None):
    """Gộp tham số người dùng với giá trị mặc định và ép về float."""
    merged = default_options(trajectory_type)
    if options:
        for key, value in options.items():
            if key in merged:
                merged[key] = float(value)
    return merged


def build_trajectory_from_spec(spec, l1, l2, elbow="up"):
    """Dựng đối tượng quỹ đạo từ dict spec thống nhất."""
    options = dict(spec.get("options", {}))
    options["elbow"] = elbow
    return make_trajectory(
        spec["trajectory_type"],
        l1=l1,
        l2=l2,
        period=float(spec["period"]),
        options=options,
    )


def validate_trajectory_spec(
    spec,
    l1,
    l2,
    elbow="up",
    max_speed_ratio=None,
    samples=41,
):
    """Kiểm tra quỹ đạo có tham chiếu khớp hợp lệ trên toàn bộ thời gian.

    Quỹ đạo phải qua được động học nghịch (không vượt vùng với tới/giới hạn
    khớp, không kỳ dị). Nếu truyền ``max_speed_ratio`` thì cũng kiểm tra vận
    tốc khớp tham chiếu không vượt quá ``max_speed_ratio * DQ_LIMITS``.

    Returns:
        tuple: ``(ok, message, max_speed_ratio_found)``.
    """
    try:
        trajectory = build_trajectory_from_spec(spec, l1=l1, l2=l2, elbow=elbow)
    except Exception as exc:
        return False, str(exc), np.inf

    duration = float(spec.get("duration", spec["period"]))
    times = np.linspace(0.0, duration, int(samples))
    max_ratio = 0.0
    try:
        for t in times:
            _, dq_ref, _ = trajectory.get_reference(float(t))
            ratio = float(np.max(np.abs(dq_ref) / DQ_LIMITS))
            max_ratio = max(max_ratio, ratio)
    except Exception as exc:
        return False, str(exc), max_ratio

    if max_speed_ratio is not None and max_ratio > float(max_speed_ratio):
        return (
            False,
            f"vận tốc tham chiếu vượt giới hạn ({max_ratio:.3f} lần DQ_LIMITS)",
            max_ratio,
        )
    return True, "", max_ratio


def make_fixed_trajectory_spec(
    trajectory_type,
    options=None,
    period=None,
    dt=DT,
    max_episode_steps=MAX_STEPS,
    l1=None,
    l2=None,
    elbow="up",
    validate=True,
):
    """Tạo spec quỹ đạo cố định (dùng cho simulation hoặc kiểm tra)."""
    if trajectory_type not in SUPPORTED_TRAJECTORY_TYPES:
        raise ValueError(
            f"Unknown trajectory type {trajectory_type!r}; "
            f"expected one of {SUPPORTED_TRAJECTORY_TYPES}."
        )
    period = default_period(trajectory_type) if period is None else float(period)
    period, duration, steps = compute_episode_timing(
        period,
        dt=dt,
        max_episode_steps=max_episode_steps,
        cycles=1,
    )
    spec = {
        "trajectory_type": trajectory_type,
        "options": _normalize_options(trajectory_type, options),
        "period": period,
        "duration": duration,
        "steps": steps,
        "cycles": 1,
        "dt": float(dt),
        "max_episode_steps": int(max_episode_steps),
    }
    if validate and l1 is not None and l2 is not None:
        ok, reason, _ = validate_trajectory_spec(
            spec, l1=l1, l2=l2, elbow=elbow, max_speed_ratio=None
        )
        if not ok:
            raise ValueError(f"Quỹ đạo không hợp lệ: {reason}")
    return spec


def _sample_options(rng, trajectory_type):
    """Sinh tham số hình học ngẫu nhiên trong vùng làm việc an toàn."""
    if trajectory_type == "cartesian_circle":
        return {
            "radius": float(rng.uniform(0.02, 0.06)),
            "x_c": float(rng.uniform(-0.05, 0.05)),
            "y_c": float(rng.uniform(0.18, 0.25)),
        }

    if trajectory_type == "cartesian_line":
        # Sinh đoạn thẳng từ tâm + hướng + chiều dài để hai đầu đều nằm trong
        # vùng với tới; IK sẽ kiểm tra lại toàn bộ quỹ đạo.
        center_x = float(rng.uniform(-0.05, 0.05))
        center_y = float(rng.uniform(0.18, 0.26))
        length = float(rng.uniform(0.05, 0.18))
        angle = float(rng.uniform(0.0, np.pi))
        half_dx = 0.5 * length * np.cos(angle)
        half_dy = 0.5 * length * np.sin(angle)
        return {
            "x0": center_x - half_dx,
            "y0": center_y - half_dy,
            "x1": center_x + half_dx,
            "y1": center_y + half_dy,
        }

    if trajectory_type == "cartesian_lemniscate":
        return {
            "a": float(rng.uniform(0.06, 0.11)),
            "b": float(rng.uniform(0.03, 0.06)),
            "y_c": float(rng.uniform(0.19, 0.26)),
        }

    if trajectory_type == "cartesian_sine":
        return {
            "a_x": float(rng.uniform(0.05, 0.11)),
            "a_y": float(rng.uniform(0.02, 0.06)),
            "waves": float(int(rng.integers(1, 4))),
            "x_c": float(rng.uniform(-0.04, 0.04)),
            "y_c": float(rng.uniform(0.19, 0.26)),
        }

    if trajectory_type == "cartesian_rounded_rectangle":
        half_width = float(rng.uniform(0.05, 0.10))
        half_height = float(rng.uniform(0.025, 0.05))
        max_radius = min(half_width, half_height)
        return {
            "half_width": half_width,
            "half_height": half_height,
            "corner_radius": float(rng.uniform(0.4, 1.0) * max_radius),
            "x_c": float(rng.uniform(-0.04, 0.04)),
            "y_c": float(rng.uniform(0.19, 0.26)),
        }

    if trajectory_type == "cartesian_triangle":
        side_length = float(rng.uniform(0.10, 0.16))
        max_radius = side_length / (2.0 * np.sqrt(3.0))
        return {
            "side_length": side_length,
            "corner_radius": float(rng.uniform(0.2, 1.0) * max_radius),
            "x_c": float(rng.uniform(-0.04, 0.04)),
            "y_c": float(rng.uniform(0.20, 0.25)),
        }

    if trajectory_type == "cartesian_spiral":
        r0 = float(rng.uniform(0.02, 0.04))
        r1 = float(rng.uniform(max(r0 + 0.015, 0.045), 0.07))
        return {
            "r0": r0,
            "r1": r1,
            "turns": float(int(rng.integers(2, 5))),
            "x_c": float(rng.uniform(-0.03, 0.03)),
            "y_c": float(rng.uniform(0.20, 0.25)),
        }

    raise ValueError(f"Unsupported trajectory type: {trajectory_type}")


def sample_trajectory_spec(
    rng,
    trajectory_type=None,
    dt=DT,
    max_episode_steps=MAX_STEPS,
    l1=0.20,
    l2=0.15,
    elbow="up",
    max_attempts=200,
    max_speed_ratio=1.0,
):
    """Lấy mẫu ngẫu nhiên một quỹ đạo + tham số + thời gian cho một episode.

    Mỗi lần gọi chọn ngẫu nhiên loại quỹ đạo (hoặc dùng ``trajectory_type``
    truyền vào), sinh tham số hình học, chọn chu kỳ T phù hợp theo loại rồi
    kiểm tra IK và giới hạn vận tốc. Nếu ứng viên không hợp lệ sẽ thử lại;
    hết số lần thử thì quay về quỹ đạo mặc định của loại đó.
    """
    if rng is None:
        rng = np.random.default_rng()

    if trajectory_type is None:
        trajectory_type = str(rng.choice(TRAINING_TRAJECTORY_TYPES))
    if trajectory_type not in SUPPORTED_TRAJECTORY_TYPES:
        raise ValueError(f"Unsupported trajectory type: {trajectory_type}")

    lo, hi = TRAJECTORY_PERIOD_RANGES.get(trajectory_type, (2.0, 10.0))
    last_reason = ""
    for _ in range(int(max_attempts)):
        options = _sample_options(rng, trajectory_type)
        requested_period = float(rng.uniform(lo, hi))
        period, duration, steps = compute_episode_timing(
            requested_period,
            dt=dt,
            max_episode_steps=max_episode_steps,
            cycles=1,
        )
        spec = {
            "trajectory_type": trajectory_type,
            "options": options,
            "period": period,
            "duration": duration,
            "steps": steps,
            "cycles": 1,
            "dt": float(dt),
            "max_episode_steps": int(max_episode_steps),
        }
        ok, reason, _ = validate_trajectory_spec(
            spec,
            l1=l1,
            l2=l2,
            elbow=elbow,
            max_speed_ratio=max_speed_ratio,
            samples=25,
        )
        if ok:
            return spec
        last_reason = reason

    # Dự phòng: quay về quỹ đạo mặc định cấu hình trong env_config.
    period, duration, steps = compute_episode_timing(
        default_period(trajectory_type),
        dt=dt,
        max_episode_steps=max_episode_steps,
        cycles=1,
    )
    fallback = {
        "trajectory_type": trajectory_type,
        "options": default_options(trajectory_type),
        "period": period,
        "duration": duration,
        "steps": steps,
        "cycles": 1,
        "dt": float(dt),
        "max_episode_steps": int(max_episode_steps),
    }
    ok, reason, _ = validate_trajectory_spec(
        fallback, l1=l1, l2=l2, elbow=elbow, max_speed_ratio=None, samples=25
    )
    if not ok:
        raise ValueError(
            "Không thể tạo quỹ đạo hợp lệ cho "
            f"{trajectory_type}: {reason}. Lỗi lấy mẫu cuối: {last_reason}"
        )
    return fallback


def summarize_trajectory_spec(spec):
    """Chuyển spec thành dict gọn, JSON-serializable để ghi info/log."""
    return {
        "trajectory_type": spec["trajectory_type"],
        "options": {
            key: float(value) for key, value in spec["options"].items()
        },
        "period": float(spec["period"]),
        "duration": float(spec["duration"]),
        "steps": int(spec["steps"]),
        "cycles": int(spec.get("cycles", 1)),
        "dt": float(spec.get("dt", DT)),
        "max_episode_steps": int(spec.get("max_episode_steps", MAX_STEPS)),
    }


def trajectory_sampling_metadata():
    """Metadata mô tả không gian lấy mẫu quỹ đạo để lưu vào config huấn luyện."""
    return {
        "supported_types": list(TRAINING_TRAJECTORY_TYPES),
        "labels": dict(TRAJECTORY_LABELS),
        "dt": float(DT),
        "max_episode_steps": int(MAX_STEPS),
        "period_ranges_s": {
            key: [float(value[0]), float(value[1])]
            for key, value in TRAJECTORY_PERIOD_RANGES.items()
        },
        "parameters": {
            key: [
                {
                    "name": item["name"],
                    "label": item["label"],
                    "unit": item["unit"],
                    "default": float(item["default"]),
                }
                for item in items
            ]
            for key, items in TRAJECTORY_PARAMETERS.items()
        },
        "timing_rule": (
            "steps = clip(round(T * cycles / DT), min_steps, max_episode_steps); "
            "duration = steps * DT; period = duration / cycles"
        ),
    }


__all__ = [
    "TRAJECTORY_LABELS",
    "TRAJECTORY_PARAMETERS",
    "TRAJECTORY_PERIOD_RANGES",
    "build_trajectory_from_spec",
    "compute_episode_timing",
    "default_options",
    "default_period",
    "make_fixed_trajectory_spec",
    "sample_trajectory_spec",
    "summarize_trajectory_spec",
    "trajectory_sampling_metadata",
    "validate_trajectory_spec",
]
