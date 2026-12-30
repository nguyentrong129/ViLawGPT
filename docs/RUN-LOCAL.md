# ViLawGPT • bản khôi phục R2AI

Chạy từ D:\CV\ViLaw\ViLawGPT bằng PowerShell. Máy cần uv và Python 3.12. Lần đầu setup_model.py tải tokenizer và E5 ONNX từ Hugging Face rồi đối chiếu SHA-256. Các lần sau dùng lại bản cục bộ.

```powershell
.\Start-ViLaw.ps1
```

Trước khi chạy, lấy cặp `vilaw_index.faiss` và `vilaw_keys.json` từ bản lưu gốc của dự án, đặt vào `data_pipeline/data/processed/`. Hai tệp này nằm ngoài Git. Engine kiểm tra SHA-256 của chỉ mục và đối chiếu khóa với kho gốc. Web không cần bộ câu hỏi dự thi.

`Start-ViLaw.ps1` tự dựng các tệp NPZ còn thiếu từ JSON của 179942, 215832 và 218107. Nếu JSON đã đổi, [dựng lại vector tương ứng](../results/BAN_GIAO.md).

Mở http://127.0.0.1:8787, API ở /docs. Dùng Ctrl+C trong cửa sổ máy chủ để dừng. Nếu môi trường thiếu thư viện, chạy uv pip install -r requirements-local.txt từ thư mục dự án.

## Bản đang chạy

- GET /health hiển thị số lượng mục, số mã văn bản và trạng thái sinh văn bản. POST /api/chat nhận question từ 3 đến 650 ký tự và top_k tùy chọn từ 1 đến 6.
- Tìm kiếm bằng E5 đa ngôn ngữ lượng tử hóa trên CPU, đối chiếu chỉ mục FAISS 768 chiều của nhóm rồi xếp lại theo từ khóa, tiêu đề, số hiệu và số điều. Phiên bản E5-small LoRA chạy riêng bằng [dòng lệnh V3](KAGGLE-V3.md). Kho web có 2.623 mục thuộc 37 mã khi nạp phần bổ sung. [Cách dựng lại](../results/BAN_GIAO.md). Truy vấn theo số hiệu và số điều được tra trực tiếp.
- Chế độ mặc định extract hiển thị nguyên văn từ kho dự thi. Trạng thái hiệu lực là dữ liệu tại thời điểm thu thập. Câu trả lời chưa được thẩm định về pháp lý. Không dựa vào kết quả này để quyết định quyền, nghĩa vụ hoặc thời hạn trước khi kiểm tra văn bản hiện hành. Không có bộ nhớ hội thoại, mỗi lượt độc lập.
- Khi không đủ tín hiệu tìm kiếm, API trả empty. Bộ lọc phạm vi dùng ngưỡng 0,88. Trên [tập hiệu chỉnh mô phỏng](../results/scope_dev.json), số câu ngoài phạm vi bị từ chối tăng từ 10/24 lên 23/24, không từ chối nhầm trong 24 câu hợp lệ. Nguồn gần về ngữ nghĩa có thể sai. Liên kết VBPL lấy theo mã trong catalog.
- Tùy chọn VILAW_GEMINI_KEY trên tiến trình máy chủ bật sinh câu trả lời bằng Gemini. Khi bật, câu hỏi và phần văn bản liên quan sẽ gửi tới Google. Chỉ bật với dữ liệu được phép gửi. Không ghi khóa vào repo. Nếu lỗi hoặc thiếu chỉ số trích dẫn hợp lệ, hệ thống quay về trích văn bản. Chưa kiểm thử trực tiếp Gemini bằng khóa thật.
- Luồng Qwen 7B nằm trong data_pipeline/src, yêu cầu riêng về GPU và thư viện. Đã sửa đường dẫn và tham số RagPipeline, chưa chạy batch. Không coi 2.000 câu trả lời lưu sẵn là đáp án chuẩn.

## Xác minh

```powershell
.venv\Scripts\python -B -m pytest -q backend/tests/test_local.py
```

Kiểm thử truy vấn, nguồn, từ chối ngoài phạm vi, dữ liệu vào, mất kết nối dịch vụ sinh. Bộ thử nhỏ để kiểm tra hồi quy. Chưa có kiểm định diện rộng, đánh giá hiệu lực hiện tại, tải đồng thời hay an toàn khi phát hành ra Internet. Chỉ lắng nghe loopback. Thư mục ViLaw-R2AI bên cạnh dự án chứa bản ZIP, README và slide gốc để phục hồi.
