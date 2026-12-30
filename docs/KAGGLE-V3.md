# ViLaw V3 · Huấn luyện và kiểm tra lại

## Dữ liệu

[Nguồn và cách tách](NGUON_DANH_GIA.md) · [Phiên bản GreenNode](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn/tree/12d76d4d04b94ceada970fcfbe7fec20bfa97389)

Bốn tệp JSONL ở `local_runs/retrieval/raw/` tương ứng corpus, queries, qrels/train và qrels/test. Đổi dấu / trong tên nhãn thành dấu gạch ngang. Các mã kiểm tra ở [khóa V3](../results/lock-v3.json). Không đưa cả thư mục local_runs lên Kaggle.

| Tập | Số câu | Công dụng |
|---|---:|---|
| Train | 2.168 | Huấn luyện tương phản với một mẫu âm khó BM25 và các tài liệu trong cùng batch |
| Validation | 240 | Chọn adapter theo MRR@5 trên 1.766 ứng viên lấy từ nhãn train và validation |
| Test | 764 | Chấm tại máy trên kho 61.425 mục |
| Cách ly | 24 | Mã câu hỏi xuất hiện ở cả hai tập gốc |

Đơn vị tách là câu hỏi. Cùng một điều luật có thể xuất hiện làm đáp án cho nhiều câu ở các tập khác nhau. Kiểm tra thêm trùng nguyên văn sau chuẩn hóa NFC, chữ thường và tách từ. Không bảo đảm loại hết câu đồng nghĩa. Đây là biến thể tự chia từ JSONL, không so trực tiếp với bảng xếp hạng bên ngoài.

## Thực nghiệm GPU

1. [Chuẩn bị dữ liệu](../backend/scripts/prepare_gpu.py) tạo cặp học, kiểm tra nhãn và chọn mẫu âm trong các tài liệu train. Lưu riêng gold.json. Thư mục input chỉ chứa passages.json, learn.json, dev.json và metadata. Thư mục blind chứa questions.json và metadata. Cả hai dataset trên Kaggle đều riêng tư.
2. [Training](../backend/scripts/train_e5.py) dùng [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) trên Tesla T4. Prefix `query: ` và `passage: `, giới hạn 64 và 160 token. Mỗi văn bản dùng tối đa 3.000 ký tự trước khi mã hóa. LoRA query/value rank 8, alpha 16, dropout 0,05, 147.456 tham số. AdamW, LR 0,0002 giảm tuyến tính, nhiệt độ 0,04, batch 24, seed 42. Sau 3 epoch, adapter bước 273 đạt validation MRR@5 cao nhất 0,86465. E5 gốc đạt 0,82861.
3. [Dự đoán](../backend/scripts/predict_gpu.py) đọc output huấn luyện, kiểm tra hash adapter rồi tìm top 10 trên toàn kho bằng vector chuẩn hóa. [Cross-Encoder đa ngữ](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) xếp hạng lại 10 ứng viên của LoRA, tối đa 256 token mỗi cặp. Cross-Encoder dùng trọng số có sẵn. Chỉ E5 được fine-tune.
4. [BM25](../backend/scripts/bm25_gpu_control.py) chạy riêng trên CPU. [Bộ chấm](../backend/scripts/report_v3.py) kiểm tra khóa, ID, số ứng viên và khớp tập ứng viên trước và sau rerank. Thời gian đo từng truy vấn sau khi nạp mô hình, không gồm dựng chỉ mục hay HTTP. Rerank gồm cả thời gian E5 LoRA. Không kết luận CPU nhanh hơn GPU từ các độ trễ này.

Hai script GPU tự cài thư viện và cần đường dẫn /kaggle, không import vào máy chủ. Mã thực thi và metadata riêng ở local_runs/retrieval/train_e5 và evaluate. Notebook chính chỉ đọc kết quả, không tự tạo phiên GPU.

## Chấm lại từ dự đoán đã tải

Từ thư mục gốc, chạy `.venv/Scripts/python -B -m backend.scripts.report_v3`. Cần giữ local_runs/retrieval cùng lock.json, gold.json, questions.json, input/passages.json, bm25.json và outputs/benchmark/predictions.json. Đối chiếu lock.json với [khóa gốc](../results/lock-v3.json). Nhãn chỉ dùng khi chấm trên máy.

Khi dựng dữ liệu từ đầu, tải bốn JSONL theo [đường dẫn đã ghim](NGUON_DANH_GIA.md), đặt tên corpus.jsonl, queries.jsonl, qrels-train.jsonl và qrels-test.jsonl. Dùng bản làm việc riêng để tránh ghi đè. Chạy lần lượt hai mô-đun backend.scripts.prepare_gpu và backend.scripts.bm25_gpu_control. Kiểm tra hash trước khi dùng lại một checkpoint. Để tái lập dự đoán trên Kaggle, gắn bộ input, bộ blind và output train vào script predict_gpu.py như cấu hình evaluate/kernel-metadata.json. Nếu huấn luyện lại và thay adapter, phải ghi nhận phiên bản mới cùng mã kiểm tra mới.

## Khôi phục

Giữ nguyên `.models/v3/vilaw_e5/`, bao gồm best.json, history.json, ba adapter và từng cặp .pt/.sha256. Checkpoint chứa LoRA, AdamW, scheduler, GradScaler, RNG CPU/GPU, bước, lịch sử và khóa dữ liệu. Thứ tự dữ liệu được tái tạo từ seed theo epoch. Lưu bước đầu, mỗi 20 bước và cuối epoch. Giữ ba mốc gần nhất. Ghi tạm rồi thay tên. Chỉ dùng output đáng tin cậy.

Nếu có bản lưu dở, gắn đúng một thư mục vilaw_e5 từ output đã lưu vào Input cùng bộ train ban đầu. Khi working trống, script sao chép thư mục và tìm mốc hợp lệ mới nhất. Nếu không gắn output và working trống, script khởi tạo từ đầu. Checkpoint trên ổ tạm Kaggle có thể mất nếu phiên bị xóa trước khi lưu output. Chưa thử chủ động ngắt GPU. Đã thử làm hỏng bản sao và đối chiếu adapter cuối bằng [verify_v3.py](../backend/scripts/verify_v3.py).

## Chạy trên máy

Dùng Python 3.12, cài `uv pip install -r requirements-v3.txt` nếu máy chưa có PyTorch. Cần chuẩn bị trước cache Hugging Face cho hai model đúng revision ghi trong local_v3.py. Dùng các lệnh từ thư mục ViLawGPT.

```powershell
.venv\Scripts\python -B -m backend.scripts.verify_v3
.venv\Scripts\python -B -m backend.scripts.local_v3 --build
.venv\Scripts\python -B -m backend.scripts.local_v3 --query "Thời gian thử việc tối đa là bao lâu?" --dense-only
.venv\Scripts\python -B -m backend.scripts.local_v3 --query "Thời gian thử việc tối đa là bao lâu?"
```

Tùy chọn --dense-only chỉ dùng E5-small LoRA. Bỏ tùy chọn này để xếp hạng lại top 10 bằng Cross-Encoder. Bản dòng lệnh tìm kiếm trên kho ViLaw có thân bài, không áp dụng ngưỡng từ chối. Bản web mặc định vẫn dùng E5-base, bộ lọc và chỉ mục gốc kèm phần bổ sung. Chỉ số GreenNode không đại diện cho web. Chưa đánh giá câu trả lời sinh bằng LLM hay hiệu lực hiện hành.
