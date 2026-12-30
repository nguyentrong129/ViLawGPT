# ViLawGPT

Tra cứu điều luật Việt Nam bằng tiếng Việt tự nhiên hoặc số hiệu văn bản. Bản cục bộ trả về trích đoạn, số điều, tên văn bản và liên kết nguồn để người đọc kiểm tra.

[Notebook](notebooks/ViLaw.ipynb) · [Bàn giao](results/BAN_GIAO.md) · [Cấu trúc thư mục](docs/CAU_TRUC.md) · [Hướng dẫn chạy](docs/RUN-LOCAL.md) · [Slide](docs/slides/slide.pdf)

[Huấn luyện E5 bằng LoRA trên Kaggle](docs/KAGGLE-V3.md) · [Nguồn đánh giá](docs/NGUON_DANH_GIA.md)

## Đánh giá trên 61.425 mục

Chấm 764 câu hỏi chưa dùng để huấn luyện hoặc chọn checkpoint. Loại 24 mã trùng giữa train và test trước khi chia dữ liệu. Mỗi câu có thể có nhiều điều liên quan. Recall là trung bình theo câu, độ trễ tính bằng ms sau khi nạp mô hình và dựng chỉ mục.

| Phương pháp | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 CPU | 0,4084 | 0,6047 | 0,6760 | 0,5137 | 0,5541 | 8,33 | 11,38 |
| E5-small gốc | 0,4548 | 0,6649 | 0,7565 | 0,5691 | 0,6153 | 10,38 | 11,49 |
| E5-small LoRA | 0,5281 | 0,6990 | 0,7624 | 0,6214 | 0,6560 | 10,28 | 11,43 |
| LoRA + Cross-Encoder | 0,4804 | 0,6558 | 0,7251 | 0,5779 | 0,6141 | 39,95 | 55,79 |

Chênh lệch MRR@5 so với E5 gốc, khoảng tin cậy 95% từ 2.000 lần lấy mẫu lại theo cặp câu hỏi

- LoRA đạt mức thay đổi 0,0523, từ 0,0328 đến 0,0730.
- LoRA và Cross-Encoder đạt mức thay đổi 0,0087, từ -0,0136 đến 0,0303.

Đây là kết quả truy xuất trên bản chia riêng từ GreenNode, không đo chất lượng tư vấn pháp luật hay điểm thi chính thức. Độ trễ của Cross-Encoder tính cả bước tìm kiếm LoRA. BM25 chạy trên CPU và ba cấu hình còn lại chạy trên GPU.

**E5-small LoRA đạt điểm cao nhất trên tập này.** Recall@1 tăng 7,33 điểm phần trăm và MRR@5 tăng 0,0523 so với E5 gốc. Xếp hạng lại bằng Cross-Encoder làm MRR@5 giảm từ 0,6214 xuống 0,5779, đồng thời tăng trung vị độ trễ từ 10,28 lên 39,95 ms. Kết quả trên kho cục bộ nhỏ khác với phép đo này.

[Kết quả chi tiết](results/gpu_metrics.json)

## Chạy trên Windows

Mở PowerShell trong thư mục ViLawGPT. Cần Python 3.12, uv và bộ dữ liệu, chỉ mục của dự án. Sau khi clone, đặt `vilaw_index.faiss` và `vilaw_keys.json` gốc vào `data_pipeline/data/processed/` theo [hướng dẫn](docs/RUN-LOCAL.md). Lần đầu cần Internet nếu chưa lưu E5.

```powershell
.\Start-ViLaw.ps1
```

Mở [giao diện](http://127.0.0.1:8787/) hoặc [tài liệu API](http://127.0.0.1:8787/docs). Thử “Khoản 2 Điều 25 BLLĐ” và “Điều 1 của 68/2025/QH15”. Nhấn Ctrl+C để dừng. Không cần khóa API cho chế độ trích văn bản.

## Kiến trúc

```mermaid
flowchart TD
    Q[Câu hỏi] --> N[Chuẩn hóa từ viết tắt]
    N --> D{Có số hiệu và số điều?}
    D -->|Có| K[Tra khóa văn bản và điều]
    D -->|Không| E[E5 đa ngôn ngữ trên CPU]
    E --> F[FAISS 768 chiều]
    F --> R[Xếp hạng theo ngữ nghĩa, từ khóa và tiêu đề]
    R --> S[Kiểm tra nguồn và chọn khoản]
    K --> S
    S --> T[Trích đoạn và liên kết nguồn hoặc từ chối]
```

Bộ gốc có 2.552 mục. Bản mới nối 71 vector vào RAM khi khởi động, tổng cộng 2.623 mục thuộc 37 mã hồ sơ. Có 2.537 mục có thân bài và 86 mục chỉ có tiêu đề. Trạng thái hiệu lực phản ánh thời điểm thu thập. Hãy kiểm tra văn bản hiện hành trước khi sử dụng.

## Đánh giá truy xuất trên web cục bộ

| Cấu hình | Hit@1 | Hit@3 | MRR@5 | Từ chối đúng |
|---|---:|---:|---:|---:|
| Bản gốc | 27/30 | 30/30 | 0,950 | 5/5 |
| BM25 toàn văn thử nghiệm | 25/30 | 30/30 | 0,911 | 5/5 |
| Bản cục bộ hiện tại | 27/30 | 30/30 | 0,950 | 5/5 |

Bộ kiểm tra nội bộ do nhóm tự biên soạn từ kho, mỗi câu có tối đa một điều tham chiếu. Chưa có điểm thi chính thức hoặc kiểm định chất lượng tư vấn. [Xem chi tiết từng câu](results/retrieval.json).

Bản [R2AI gốc](docs/README-R2AI.md) mô tả cả luồng thử nghiệm GPU và cấu hình lịch sử. Dùng hướng dẫn cục bộ ở trên để chạy phiên bản này.
