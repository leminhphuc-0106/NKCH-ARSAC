"""Siêu tham số và cấu hình chung cho quá trình huấn luyện SAC."""


class ConfigTraining:
    """Nơi tập trung mọi siêu tham số của bài toán huấn luyện.

    Chỉnh sửa tại đây là đủ để thay đổi seed, tỉ lệ chia tập, siêu tham số SAC,
    tần suất đánh giá/checkpoint và thiết bị chạy.
    """

    # ============================================================
    # 1. KHẢ NĂNG TÁI LẬP
    # ============================================================
    SEED = 42

    # ============================================================
    # 2. CHIA TẬP DỮ LIỆU (phần còn lại dành cho Test)
    # ============================================================
    TRAIN_RATIO = 2.0 / 3.0
    VALIDATION_RATIO = 1.0 / 6.0

    # ============================================================
    # 3. SỐ LƯỢNG HUẤN LUYỆN
    # ============================================================
    TRAIN_PASSES = 1
    # Số episode liên tiếp dùng cùng một bộ tham số vật lý.
    EPISODES_PER_PARAMETER = 5
    # None = tự tính bằng len(train_df) * max_steps * TRAIN_PASSES.
    TOTAL_TRAIN_TIMESTEPS = None

    # ============================================================
    # 4. SIÊU THAM SỐ SAC
    # ============================================================
    BUFFER_SIZE = 1_000_000
    LEARNING_STARTS = 10_000
    BATCH_SIZE = 256
    GAMMA = 0.99
    TAU = 0.005
    LEARNING_RATE = 3e-5
    TRAIN_FREQ = 1
    GRADIENT_STEPS = 1
    NET_ARCH = [256, 256]

    # ============================================================
    # 5. XÁC THỰC VÀ CHECKPOINT
    # ============================================================
    VALIDATION_SUBSET_SIZE = 128
    EVAL_FREQ = 50_000
    CHECKPOINT_FREQ = 50_000

    # ============================================================
    # 6. THIẾT BỊ
    # ============================================================
    DEVICE = "cuda"

    # ============================================================
    # 7. LƯU TRỮ VÀ KIỂM TRA CUỐI CÙNG
    # ============================================================
    SAVE_REPLAY_BUFFER = False
    RUN_FINAL_TEST = True
    SAVE_TEST_TRACES = False
