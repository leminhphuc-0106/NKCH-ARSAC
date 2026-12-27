
import numpy as np


# ============================================================
# 1. CẤU HÌNH MÔ PHỎNG
# ============================================================

DT = 0.02                   # Bước thời gian mô phỏng (s)
EPISODE_TIME = 10.0              # Thời lượng mỗi episode (s)
MAX_STEPS = int(round(EPISODE_TIME / DT))  # Tổng số bước mô phỏng

# Loại quỹ đạo tham chiếu. Chọn một trong:
#   "cartesian_lemniscate"        - hình số 8
#   "cartesian_circle"            - hình tròn
#   "cartesian_line"              - đoạn thẳng qua lại
#   "cartesian_sine"              - đường hình sin
#   "cartesian_rounded_rectangle" - hình chữ nhật bo góc
#   "cartesian_triangle"          - hình tam giác đều bo góc
#   "cartesian_spiral"            - hình xoắn ốc
TRAJECTORY_TYPE = "cartesian_lemniscate"  # Loại quỹ đạo tham chiếu mặc định
TRAJECTORY_CYCLES = 1            # Số chu kỳ quỹ đạo trong một episode
TRAJECTORY_PERIOD = EPISODE_TIME # Chu kỳ hoàn thành quỹ đạo (s)

# Hình học quỹ đạo lemniscate (cm)
LEMNISCATE_A_CM = 13.0           # Biên độ theo trục x (cm)
LEMNISCATE_B_CM = 6.0            # Biên độ theo trục y (cm)
LEMNISCATE_YC_CM = 23.0          # Độ lệch tâm quỹ đạo theo trục y (cm)

# Hình học quỹ đạo hình tròn (cm)
CIRCLE_RADIUS_CM = 2.0           # Bán kính hình tròn (cm)
CIRCLE_XC_CM = 0.0               # Tâm hình tròn theo trục x (cm)
CIRCLE_YC_CM = 23.0              # Tâm hình tròn theo trục y (cm)

# Hình học quỹ đạo đoạn thẳng (cm)
LINE_X0_CM = -10.0               # Điểm đầu theo trục x (cm)
LINE_Y0_CM = 23.0                # Điểm đầu theo trục y (cm)
LINE_X1_CM = 10.0                # Điểm cuối theo trục x (cm)
LINE_Y1_CM = 23.0                # Điểm cuối theo trục y (cm)

# Hình học quỹ đạo hình sin (cm)
SINE_AX_CM = 10.0                # Biên độ dao động theo trục x (cm)
SINE_AY_CM = 4.0                 # Biên độ dao động theo trục y (cm)
SINE_WAVES = 2                   # Số chu kỳ sin theo trục y trong một chu kỳ quỹ đạo
SINE_XC_CM = 0.0                 # Tâm hình sin theo trục x (cm)
SINE_YC_CM = 23.0                # Tâm hình sin theo trục y (cm)

# Hình học quỹ đạo hình chữ nhật bo góc (cm)
ROUNDED_RECT_HALF_WIDTH_CM = 10.0   # Nửa chiều rộng (cm)
ROUNDED_RECT_HALF_HEIGHT_CM = 5.0   # Nửa chiều cao (cm)
ROUNDED_RECT_RADIUS_CM = 3.0        # Bán kính bo góc (cm)
ROUNDED_RECT_XC_CM = 0.0            # Tâm hình theo trục x (cm)
ROUNDED_RECT_YC_CM = 23.0           # Tâm hình theo trục y (cm)

# Hình học quỹ đạo hình tam giác đều bo góc (cm)
TRIANGLE_SIDE_CM = 16.0              # Độ dài cạnh tam giác (cm)
TRIANGLE_CORNER_RADIUS_CM = 2.0      # Bán kính bo góc tại các đỉnh (cm)
TRIANGLE_XC_CM = 0.0                 # Tâm tam giác theo trục x (cm)
TRIANGLE_YC_CM = 23.0                # Tâm tam giác theo trục y (cm)

# Hình học quỹ đạo hình xoắn ốc (cm)
SPIRAL_R0_CM = 4.0               # Bán kính trong (cm)
SPIRAL_R1_CM = 8.0               # Bán kính ngoài (cm)
SPIRAL_TURNS = 3.0               # Số vòng xoắn mỗi chu kỳ
SPIRAL_XC_CM = 0.0               # Tâm xoắn ốc theo trục x (cm)
SPIRAL_YC_CM = 23.0              # Tâm xoắn ốc theo trục y (cm)


# ============================================================
# 2. GIỚI HẠN KHỚP CỦA ROBOT
# ============================================================

Q_MIN = np.array([0.0, -np.pi], dtype=np.float64)  # Góc khớp tối thiểu (rad)
Q_MAX = np.array([np.pi, np.pi], dtype=np.float64) # Góc khớp tối đa (rad)

DQ_LIMITS = np.array([3.6652, 2.618], dtype=np.float64)  # Giới hạn vận tốc hai khớp (rad/s)
VELOCITY_SAFETY_FRACTION = 0.95  # Hệ số an toàn vận tốc (95% giới hạn)


# ============================================================
# 3. GIỚI HẠN MÔ-MEN ĐỘNG CƠ VÀ BỘ LỌC
# ============================================================

TORQUE_LIMITS = np.array([0.7845, 0.49], dtype=np.float64)  # Giới hạn mô-men hai khớp (N·m)

TORQUE_FILTER_ALPHA_REFERENCE_DT = 0.01  # Bước thời gian tham chiếu của bộ lọc (s)
TORQUE_FILTER_ALPHA_REFERENCE = 0.2      # Hệ số lọc tại bước thời gian tham chiếu

TORQUE_FILTER_ALPHA = 1.0 - (1.0 - TORQUE_FILTER_ALPHA_REFERENCE) ** (
    DT / TORQUE_FILTER_ALPHA_REFERENCE_DT
)  # Hệ số lọc được hiệu chỉnh theo bước thời gian DT

if not 0.0 < TORQUE_FILTER_ALPHA <= 1.0:
    raise ValueError("TORQUE_FILTER_ALPHA must be in the interval (0, 1].")


# ============================================================
# 4. CẤU HÌNH NHIỄU
# ============================================================

POSITION_NOISE_STD = 0.001       # Độ lệch chuẩn nhiễu vị trí khớp (rad)
VELOCITY_NOISE_STD = 0.001       # Độ lệch chuẩn nhiễu vận tốc khớp (rad/s)
ACCELERATION_NOISE_STD = 0.0     # Độ lệch chuẩn nhiễu gia tốc khớp (rad/s²)


# ============================================================
# 5. CẤU HÌNH HÀM THƯỞNG
# ============================================================

W_POSITION = 4.0                 # Trọng số phạt sai số vị trí
W_VELOCITY = 4.0                 # Trọng số phạt sai số vận tốc
W_ACCELERATION = 2.5             # Trọng số phạt sai số gia tốc
W_TORQUE = 0.001                 # Trọng số phạt độ lớn mô-men
W_TORQUE_SMOOTHNESS = 1.5        # Trọng số phạt sự thay đổi mô-men
OUT_OF_BOUNDS_PENALTY = 10.0     # Mức phạt khi vượt giới hạn khớp

# Thang chuẩn hóa sai số trước khi tính bình phương
ERROR_SCALE_POSITION = np.array([np.pi, np.pi], dtype=np.float64)  # Thang chuẩn hóa sai số vị trí (rad)
ERROR_SCALE_VELOCITY = DQ_LIMITS.copy()  # Thang chuẩn hóa sai số vận tốc (rad/s)
ERROR_SCALE_ACCELERATION = np.array([20.0, 50.0], dtype=np.float64)  # Thang chuẩn hóa sai số gia tốc (rad/s²)


# ============================================================
# 6. TRỌNG LỰC VÀ MẬT ĐỘ KHÔNG KHÍ
# ============================================================

GRAVITY = 9.81                    # Gia tốc trọng trường (m/s²)
AIR_DENSITY = 1.204               # Mật độ không khí (kg/m³)


# ============================================================
# 7. TÊN CÁC THÔNG SỐ VẬT LÝ
# ============================================================

PARAMETER_NAMES = (
    "m1",       # Khối lượng khâu 1 (kg)
    "m2",       # Khối lượng khâu 2 (kg)
    "mm2",      # Khối lượng rô-to động cơ khớp 2 (kg)
    "R_motor2", # Bán kính rô-to động cơ khớp 2 (m)
    "l1",       # Chiều dài khâu 1 (m)
    "l2",       # Chiều dài khâu 2 (m)
    "b1",       # Bề dày khâu 1 (m)
    "b2",       # Bề dày khâu 2 (m)
    "fv1",      # Hệ số ma sát nhớt khớp 1 (N·m·s/rad)
    "fv2",      # Hệ số ma sát nhớt khớp 2 (N·m·s/rad)
    "Cd1",      # Hệ số cản khí động khâu 1
    "Cd2",      # Hệ số cản khí động khâu 2
)


# ============================================================
# 8. THÔNG SỐ VẬT LÝ DANH ĐỊNH
# ============================================================

s1 = (0.04 * np.pi + 0.2) * 0.005  # Tiết diện phụ khâu 1 (m²)
s2 = (0.03 * np.pi + 0.15) * 0.005  # Tiết diện phụ khâu 2 (m²)

NOMINAL_PARAMETERS = {
    "m1": 0.1362,       # Khối lượng khâu 1 (kg)
    "m2": 0.082,        # Khối lượng khâu 2 (kg)
    "mm2": 0.105,       # Khối lượng rô-to động cơ khớp 2 (kg)
    "R_motor2": 0.025 / 2.0,  # Bán kính rô-to động cơ khớp 2 (m)
    "l1": 0.20,         # Chiều dài khâu 1 (m)
    "l2": 0.15,         # Chiều dài khâu 2 (m)
    "b1": 0.04,         # Bề dày khâu 1 (m)
    "b2": 0.03,         # Bề dày khâu 2 (m)
    "fv1": 1.204 * s1,  # Hệ số ma sát nhớt khớp 1
    "fv2": 1.204 * s2,  # Hệ số ma sát nhớt khớp 2
    "Cd1": 1.15,        # Hệ số cản khí động khâu 1
    "Cd2": 1.15,        # Hệ số cản khí động khâu 2
}
