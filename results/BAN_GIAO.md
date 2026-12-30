# ViLawGPT · Bàn giao V3 và web cục bộ

Mở [README](../README.md) để chạy web và [notebook](../notebooks/ViLaw.ipynb) để xem ví dụ, kết quả và các truy vấn dễ nhầm. Chọn kernel Python trong .venv. Mặc định notebook đọc điểm đã lưu. Đặt RUN_EVAL thành True nếu muốn tính lại.

## Mô hình V3

[Huấn luyện riêng tư](https://www.kaggle.com/code/tqn1294/vilaw-e5-lora-training-v3) · [Đánh giá riêng tư](https://www.kaggle.com/code/tqn1294/vilaw-e5-blind-benchmark-v3) · [Cách chạy và khôi phục](../docs/KAGGLE-V3.md) · [Kiểm tra checkpoint](checkpoint-v3.json)

LoRA cập nhật 147.456 tham số của multilingual-e5-small trên Tesla T4. Mô hình học từ 2.168 câu với mẫu âm khó BM25. Trên 240 câu validation và 1.766 ứng viên, MRR@5 tăng từ 0,8286 lên 0,8492, 0,8599 rồi 0,8647 qua ba epoch. Loss trung bình giảm từ 0,8694 ở epoch đầu xuống 0,3526 ở epoch cuối. Chọn adapter-273 theo validation.

Giữ thư mục .models/v3/vilaw_e5 gồm các adapter, checkpoint bước 240, 260, 273 và tệp kiểm tra. Đã đối chiếu 48 tensor với checkpoint 273 và thử khôi phục về bước 240 khi bản sao 260 bị hỏng. Chưa thử ngắt máy Kaggle thật. Chỉ mục local-384.npz dùng riêng cho V3.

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

[Kết quả chi tiết](gpu_metrics.json)

### So sánh trên kho cục bộ

| Cấu hình | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| E5-small LoRA | 24/30 | 29/30 | 30/30 | 0,8844 |
| LoRA và Cross-Encoder | 27/30 | 30/30 | 30/30 | 0,9389 |
| Web E5-base và luật tra cứu | 27/30 | 30/30 | 30/30 | 0,9500 |

[Đối chiếu từng câu của V3](local-v3.json) dùng 30 câu có nhãn và 2.537 mục có thân bài. Web xét cả 86 mục chỉ có tiêu đề và dùng thêm tra cứu theo số hiệu. V3 không có bộ từ chối nên không chấm 5 câu ngoài phạm vi. Kết quả này chưa cho thấy lợi ích khi thay cấu hình web mặc định. Chạy lại bằng lệnh `.venv/Scripts/python -B -m backend.scripts.check_local_v3` sau khi dựng chỉ mục V3.

## Gợi ý viết CV

Tinh chỉnh multilingual-e5-small bằng LoRA và mẫu âm khó BM25 trên GPU Tesla T4 cho truy xuất điều luật tiếng Việt. Trên 764 câu kiểm tra và 61.425 mục, nâng Recall@1 từ 45,48% lên 52,81% và MRR@5 từ 0,5691 lên 0,6214 so với mô hình gốc. Đo độ trễ truy xuất trung vị 10,28 ms sau khi nạp chỉ mục.

## Những thay đổi cần giữ

- [Sơ đồ thư mục và sao lưu](../docs/CAU_TRUC.md) giải thích vai trò từng phần. Bản README và Colab trước khi sắp xếp được giữ trong docs/README-R2AI.md và local_runs/ViLaw-Colab-original.ipynb. local_runs/before-reorg.zip lưu một số tệp mã và tài liệu trước sửa, không chứa toàn bộ mô hình hay dữ liệu.
- [Truy xuất](../backend/app/search.py) hỗ trợ viết tắt như BLLĐ, BLDS, HĐLĐ và CTCP. Khi có số hiệu cùng điều, tra khóa trực tiếp. Nếu chỉ định khoản đánh số, lấy phần tương ứng trong điều. Một số định dạng phức tạp như trích nhiều điều, điểm lồng nhau chưa được kiểm định.
- [Bộ dữ liệu bổ sung](../data_pipeline/data/supplement/179942.json) gồm 59 điều được tách từ bản lưu VBPL 179942. Đã đối chiếu tiêu đề, số hiệu với [Cổng Chính phủ](https://vanban.chinhphu.vn/?docid=214597&pageid=27160). Bản lưu không bảo đảm văn bản còn nguyên hiệu lực. Không xác minh được phiên bản hiện hành trực tiếp trên VBPL do lỗi chứng chỉ.
- [Nghị định 293/2025/NĐ-CP](https://vanban.chinhphu.vn/?classid=1&docid=215832&pageid=27160&typegroupid=4) bổ sung 5 điều theo [toàn văn](https://xaydungchinhsach.chinhphu.vn/nghi-dinh-so-293-2025-nd-cp-quy-dinh-muc-luong-toi-thieu-doi-voi-nguoi-lao-dong-lam-viec-theo-hop-dong-lao-dong-119251110172808433.htm), không gồm phụ lục. Chưa kiểm tra hiệu lực hiện hành. Khi đó kho có 2.616 mục.
- [Nghị định 161/2026/NĐ-CP](https://vanban.chinhphu.vn/?classid=1&docid=218107&orggroupid=2&pageid=27160) bổ sung 7 điều, nâng tổng lên 2.623 mục. Trạng thái hiệu lực hiện hành trong ứng dụng vẫn là “Chưa xác minh”.
- Chỉ mục FAISS, embedding dự phòng, dấu tiến độ và E5 cũ giữ nguyên. Tệp 179942.npz bổ sung 59 vector 768 chiều. Mỗi phần bổ sung cần có cặp JSON và NPZ. Kiểm tra /health để nhận biết. 37 mã hồ sơ tương ứng 36 số hiệu, có hai hồ sơ cùng 59/2020/QH14. 86 mục gốc thiếu thân bài theo kiểm tra số dòng.

## Tái lập trong PowerShell

Đi từ thư mục gốc. Sáu lệnh đầu dùng để dựng lại phần bổ sung. Khi đã có JSON trong Git, chỉ cần các lệnh embed_supplement. Bản cục bộ đã có các tệp này.

```powershell
.venv\Scripts\python -B -m data_pipeline.builders.supplement
.venv\Scripts\python -B -m backend.scripts.embed_supplement
.venv\Scripts\python -B -m data_pipeline.builders.expand_law
.venv\Scripts\python -B -m backend.scripts.embed_supplement --doc 215832
.venv\Scripts\python -B -m data_pipeline.builders.public_wages
.venv\Scripts\python -B -m backend.scripts.embed_supplement --doc 218107
.venv\Scripts\python -B -m backend.scripts.evaluate_local
.venv\Scripts\python -B -m pytest -q backend/tests
```

## Đọc kết quả

[35 câu kiểm tra](../tests_data/holdout.json) được biên soạn tách biệt với quá trình viết thuật toán. Script kiểm tra SHA-256 trước khi chấm, quy đổi khóa thành cặp số hiệu và số điều để xử lý trùng hồ sơ. 30 câu có nhãn theo nội dung kho, 5 câu ngoài phạm vi. Không dùng 2.000 câu dự thi không nhãn hoặc kết quả máy sinh làm đáp án. Không dùng bộ kiểm tra nhỏ này để điều chỉnh tham số.

| Chỉ số | Gốc | Thử BM25 | Hiện tại |
|---|---:|---:|---:|
| Hit@1 | 90% | 83,33% | 90% |
| Hit@3 và Hit@5 | 100% | 100% | 100% |
| MRR@5 | 0,950 | 0,911 | 0,950 |
| Từ chối ngoài phạm vi | 5/5 | 5/5 | 5/5 |
| Trung vị truy vấn trên 35 câu | 42,1 ms | 53,5 ms | 43,6 ms |

Đây là lần đo CPU tại máy dự án, bỏ thời gian khởi động và HTTP. Mỗi câu có một điều đích nên Hit@k tương đương Recall@k trên bộ nhãn này. MRR@5 lấy trung bình nghịch đảo thứ hạng, tính 0 khi không tìm thấy. BM25 dùng toàn văn và trọng số tiêu đề, giữ ở chế độ thử vì kém hơn cách xếp hạng đang dùng. Các thay đổi đồng thời về corpus và phân tích câu khiến so sánh gốc với bản mới không cô lập được từng yếu tố. Điểm nội bộ không phải điểm thi.

**Hai phép kiểm tra định danh độc lập** sử dụng câu mẫu có cả số hiệu lẫn điều.

- Với 68/2025/QH15, từ 0/59 lên 59/59 do bổ sung văn bản còn thiếu. Chỉ đo khả năng tra đúng khóa.
- Với 59 điều đầu 45/2019/QH14 đã có ở cả hai bản, cả hai trả đúng 59/59. Trung vị giảm từ 10,921 ms xuống 0,427 ms khi bỏ qua bước mã hóa E5. Tốc độ thực tế phụ thuộc máy.

[Chi tiết lần chạy](retrieval.json) gồm khóa dự đoán và thứ hạng, theo đúng thứ tự câu hỏi. Các phép thử không đánh giá chất lượng Gemini, Qwen, hiệu lực pháp luật hoặc độ chính xác lời tư vấn.

## Cơ sở nghiên cứu và hướng tiếp theo

[ViDRILL](https://aclanthology.org/2025.vlsp-1.17/) gợi ý kết hợp truy xuất từ khóa, vector và bước xếp hạng lại. [Nghiên cứu truy xuất luật Việt Nam](https://arxiv.org/abs/2409.13699) gợi ý tách theo khoản rồi quy về điều. Bản này thử BM25 và giữ khoản làm đoạn trích, chưa huấn luyện bộ xếp hạng lại. Cần tập phát triển riêng và tập kiểm tra mới do người có chuyên môn gắn nhãn trước khi kết luận. [VLQA](https://arxiv.org/abs/2507.19995) là nguồn tham khảo, chưa nhập dữ liệu vì chưa xác minh được bản phân phối phù hợp.
