"""Mã nguồn của dự án huấn luyện SAC cho robot 2R.

Cấu trúc gói:
    - ``config``     : cấu hình đường dẫn, robot/môi trường và siêu tham số.
    - ``core``       : động lực học, quỹ đạo tham chiếu và hàm thưởng.
    - ``env``        : môi trường Gymnasium và bộ lấy mẫu tham số.
    - ``data``       : nạp/lọc/chia tập tham số từ Excel.
    - ``evaluation`` : đánh giá mô hình trên tập tham số.
    - ``training``   : callback huấn luyện, checkpoint, validation.
"""
