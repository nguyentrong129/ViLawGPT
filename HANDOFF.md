# Bàn giao ViLawGPT · 30/12/2026

- Engine mặc định có 2.623 mục, 37 mã hồ sơ, 36 số hiệu. Trong đó 2.537 mục có thân bài.
- Đã kiểm tra 7 điều của Nghị định 161/2026/NĐ-CP. Hiệu lực hiện hành vẫn chưa xác minh.
- Ngưỡng scope_gate 0,88 từ 48 câu mô phỏng. Từ chối đúng 23/24, từ chối nhầm 0/24.
- Xem docs/NGUON_DANH_GIA.md để phân biệt các tập đánh giá.
- Start-ViLaw.ps1 kiểm tra cặp FAISS và khóa gốc ngoài Git, dựng NPZ còn thiếu theo docs/RUN-LOCAL.md.
- Đã bổ sung số hiệu văn bản mở rộng cho phép chấm V3 và cập nhật kết quả cục bộ.

## Đã chạy bằng Python của .venv
- pytest -q backend/tests đạt 43 test và 12 subtest.
- Kiểm tra Engine gốc, không mở rộng và mặc định lần lượt có 2.552, 2.611 và 2.623 mục.
- Thử phần dựng NPZ trong thư mục tạm được 59, 5 và 7 vector 768 chiều.
- backend.scripts.calibrate_scope tái lập ngưỡng 0,88 với đầu ra tạm.
- backend.scripts.evaluate_local đạt Hit@1 27/30 và từ chối đúng 5/5 trên web cục bộ.
- backend.scripts.check_local_v3 đạt Hit@1 24/30 với LoRA và 27/30 sau xếp hạng lại.

## Còn lại
- GitHub trả 404 cho nNm205/ViLawGPT khi kiểm tra quyền. Xác nhận quyền hoặc đích trước khi đồng bộ main.
- Chưa thử cài từ máy sạch, chưa chạy lại huấn luyện GPU. V3 cần cache mô hình và có thể cần mạng.