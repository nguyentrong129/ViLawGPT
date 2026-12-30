# ViLawGPT · Tra cứu pháp luật Việt Nam

ViLawGPT giúp người đọc tìm điều luật từ một câu hỏi tiếng Việt hoặc tra thẳng đến một khoản khi đã biết số hiệu văn bản. Ứng dụng mặc định trích nguyên văn và đính kèm nguồn để người đọc đối chiếu.

[Notebook dự án](notebooks/ViLaw.ipynb) · [Slide dự án](docs/slides/slide.pdf) · [Mã nguồn truy xuất](backend/app/search.py) · [Kết quả thực nghiệm](results/BAN_GIAO.md)

## Từ câu hỏi đến điều luật

Hai truy vấn dưới đây đều đưa **Điều 25 Bộ luật Lao động 2019** lên vị trí đầu trong lần thử với API cục bộ.

| Người dùng nhập | Hệ thống xử lý | Kết quả hiển thị |
|---|---|---|
| Thời gian thử việc tối đa là bao lâu? | Tìm theo ngữ nghĩa, sau đó xếp hạng theo từ khóa và tiêu đề | Trích đoạn về thời gian thử việc kèm nguồn |
| Khoản 2 Điều 25 của 45/2019/QH14 | Tra theo số hiệu và số điều, sau đó chọn khoản | Nguyên văn khoản 2 kèm liên kết đến văn bản |

## Kiến trúc ứng dụng

Bản web chạy trên CPU với **Python, FastAPI, ONNX Runtime và FAISS**. Kho cục bộ có 2.623 mục thuộc 37 hồ sơ văn bản, gồm 2.537 mục có nội dung và 86 mục chỉ có tiêu đề.

```mermaid
flowchart TD
    A["Câu hỏi tiếng Việt"] --> B["Chuẩn hóa câu hỏi và chữ viết tắt"]
    B --> C{"Có số hiệu văn bản và số điều?"}
    C -->|Có| D["Tra trực tiếp theo khóa"]
    C -->|Không| E["Mã hóa bằng multilingual-e5-base"]
    E --> F["Tìm vector gần nhất bằng FAISS"]
    F --> G["Lọc theo phạm vi và xếp hạng kết quả"]
    D --> H["Chọn đoạn trích và gắn nguồn"]
    G -->|Có căn cứ| H
    G -->|Thiếu căn cứ| I["Đề nghị bổ sung thông tin"]
```

- **Tra cứu trực tiếp** bỏ qua bước mã hóa câu hỏi khi câu hỏi có cả số hiệu văn bản và số điều. Trên [59 truy vấn theo số điều](results/BAN_GIAO.md), cả hai phiên bản đều tìm đúng 59/59. Trung vị thời gian tra cứu giảm từ 10,92 xuống 0,43 ms trên máy thử nghiệm.
- **Tra cứu theo ngữ nghĩa** kết hợp độ tương đồng vector 768 chiều với tín hiệu từ khóa và tiêu đề. [Bộ lọc phạm vi](backend/app/scope.py) dùng ngưỡng 0,88 được chọn trên [48 câu mô phỏng](results/scope_dev.json).
- **Trả lời có nguồn** hoạt động không cần khóa API. Nếu bật Gemini, máy chủ gửi câu hỏi và đoạn trích đến Google. Khi dịch vụ lỗi hoặc trích dẫn không hợp lệ, ứng dụng quay về trích nguyên văn.

## Thực nghiệm truy xuất

### Tinh chỉnh E5-small bằng LoRA

Thí nghiệm so sánh bốn phương pháp tìm kiếm trên **61.425 mục và 764 câu hỏi** từ GreenNode. Trước khi chia dữ liệu, nhóm loại 24 mã câu hỏi trùng giữa tập huấn luyện và tập kiểm tra. Các câu dùng để chấm điểm được giữ riêng trong quá trình huấn luyện và chọn phiên bản mô hình.

| Phương pháp | Recall@1 | Recall@5 | MRR@5 | Trung vị | p95 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0,4084 | 0,6760 | 0,5137 | 8,33 ms | 11,38 ms |
| E5-small gốc | 0,4548 | 0,7565 | 0,5691 | 10,38 ms | 11,49 ms |
| **E5-small + LoRA** | **0,5281** | **0,7624** | **0,6214** | 10,28 ms | 11,43 ms |
| LoRA + Cross-Encoder | 0,4804 | 0,7251 | 0,5779 | 39,95 ms | 55,79 ms |

**LoRA tăng Recall@1 thêm 7,33 điểm phần trăm** so với E5-small gốc. MRR@5 tăng 0,0523 với khoảng tin cậy 95% từ 0,0328 đến 0,0730, ước lượng bằng 2.000 lần lấy mẫu lại theo cặp câu hỏi.

Bước xếp hạng lại bằng Cross-Encoder làm MRR@5 giảm từ 0,6214 xuống 0,5779 và tăng độ trễ trung vị gần bốn lần. Trong thí nghiệm này, E5-small tinh chỉnh bằng LoRA cho kết quả tốt nhất khi dùng riêng.

BM25 chạy trên CPU, các mô hình E5 chạy trên GPU. Độ trễ được đo sau khi nạp mô hình và dựng chỉ mục. Mỗi câu có thể có nhiều điều liên quan. Recall@k đo tỷ lệ điều liên quan tìm được trong k kết quả đầu, còn MRR@5 ưu tiên kết quả đúng xuất hiện ở thứ hạng cao.

[Nguồn dữ liệu và cách chia tập](docs/NGUON_DANH_GIA.md) · [Huấn luyện trên Kaggle](docs/KAGGLE-V3.md) · [Số liệu đầy đủ](results/gpu_metrics.json)

### Kiểm thử bản web cục bộ

Bản web dùng **E5-base** và bộ quy tắc tra cứu riêng. Trên [35 câu kiểm thử nội bộ](tests_data/holdout.json), hệ thống tìm đúng điều tham chiếu ở vị trí đầu cho **27/30 câu**, trong ba kết quả đầu cho **30/30 câu** và từ chối đúng **5/5 câu ngoài phạm vi**.

Bộ câu hỏi nhỏ này dùng để phát hiện lỗi hồi quy. Hai phép đánh giá dùng kho văn bản và cách gán nhãn khác nhau nên không thể so sánh trực tiếp điểm số. [Xem kết quả từng câu](results/retrieval.json).

## Chạy trên Windows

> **Dữ liệu cần chuẩn bị** — Hai tệp gốc `vilaw_index.faiss` và `vilaw_keys.json` nằm ngoài Git. Cần có cả hai tệp từ bộ dữ liệu dự án để khởi động ứng dụng. Bạn có thể xem mã nguồn, notebook và kết quả đánh giá ngay trên GitHub.

1. Cài Python 3.12 và `uv`, sau đó mở PowerShell tại thư mục gốc của repo.
2. Đặt hai tệp trên vào `data_pipeline/data/processed/`.
3. Chạy lệnh dưới đây. Lần đầu cần Internet để cài thư viện và tải mô hình. Script kiểm tra mã SHA-256 và dựng các vector bổ sung còn thiếu.

```powershell
.\Start-ViLaw.ps1
```

Mở [giao diện tra cứu](http://127.0.0.1:8787/) hoặc [tài liệu API](http://127.0.0.1:8787/docs). Để thử trực tiếp, gửi yêu cầu `POST /api/chat` với nội dung sau.

```json
{
  "question": "Thời gian thử việc tối đa là bao lâu?",
  "top_k": 3
}
```

Phản hồi gồm câu trả lời (`answer`), nguồn (`sources`), chế độ trả lời (`mode`) và thời gian xử lý (`ms`). Để chạy bộ kiểm thử, mở một cửa sổ PowerShell khác tại thư mục gốc.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q backend/tests
```

[Hướng dẫn cài đặt](docs/RUN-LOCAL.md) · [Cấu trúc thư mục](docs/CAU_TRUC.md) · [API FastAPI](backend/app/main.py) · [Bộ kiểm thử](backend/tests) · [Tài liệu R2AI gốc](docs/README-R2AI.md)

## Phạm vi sử dụng

ViLawGPT hỗ trợ tra cứu và nghiên cứu truy xuất thông tin. Điểm đánh giá phản ánh khả năng tìm điều luật trong các tập dữ liệu đã nêu. Kho có thể thiếu văn bản mới hoặc chưa cập nhật tình trạng hiệu lực. Hãy đối chiếu với nguồn chính thức trước khi áp dụng.
