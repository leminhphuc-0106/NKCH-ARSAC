"""Menu terminal để chọn mô hình đã huấn luyện."""


def print_menu(records):
    """In danh sách mô hình kèm thông tin để người dùng chọn."""
    print("\n" + "=" * 72)
    print("       CHỌN MÔ HÌNH STABLE-BASELINES3 ĐÃ HUẤN LUYỆN")
    print("=" * 72)
    for i, rec in enumerate(records, 1):
        mode = "Adaptive" if rec.adaptive_reward else "Non-Adaptive"
        print(f"\n[{i}] {rec.label()}")
        print(f"    Chế độ     : {mode}")
        print(f"    Loại       : {rec.kind}")
        print(f"    Mô hình    : {rec.model_path}")
        print(f"    VecNormalize: {rec.vec_path}")
        if not rec.config:
            print("    Cảnh báo   : Không tìm thấy training_config.json")
    print("\n[0/q] Thoát")
    print("-" * 72)


def select_model(records):
    """Vòng lặp đọc lựa chọn của người dùng và trả về mô hình được chọn.

    Returns:
        ModelRecord | None: mô hình được chọn, hoặc ``None`` nếu người dùng thoát.
    """
    print_menu(records)
    while True:
        choice = input("Chọn mô hình: ").strip().lower()
        if choice in ("0", "q", "quit", "exit"):
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(records):
            return records[int(choice) - 1]
        print("Lựa chọn không hợp lệ.")
