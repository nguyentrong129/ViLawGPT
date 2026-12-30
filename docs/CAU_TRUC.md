# ViLawGPT · Tìm tệp và sao lưu

Mọi đường dẫn trong bảng tính từ thư mục gốc `D:\CV\ViLaw\ViLawGPT`. Để chạy bản cục bộ, mở PowerShell tại đây và dùng `.\Start-ViLaw.ps1`. Xem [hướng dẫn chạy](RUN-LOCAL.md) nếu cần cài đặt lại.

## Bản cục bộ đọc những gì?

1. [Start-ViLaw.ps1](../Start-ViLaw.ps1) chuẩn bị môi trường Python rồi gọi [setup_model.py](../setup_model.py) để kiểm tra E5. Tệp mô hình thiếu hoặc sai mã kiểm tra sẽ được tải lại.
2. [backend/app/main.py](../backend/app/main.py) phục vụ giao diện và API. [search.py](../backend/app/search.py) mã hóa câu hỏi bằng E5 trên CPU, tìm mục liên quan trong FAISS rồi xếp hạng lại.
3. Giao diện hiển thị đoạn trích và nguồn. Khi bật tùy chọn Gemini, câu hỏi và trích đoạn được gửi đến dịch vụ bên ngoài. Không đưa khóa API vào bản bàn giao.

| Đường dẫn | Chức năng |
|---|---|
| `.models/` | Mô hình E5 lượng tử hóa `model_qint8_avx512_vnni.onnx` và `tokenizer.json`. Sao lưu cả hai để khởi động khi không có mạng |
| `backend/app/static/` | Giao diện trong `index.html`, `app.css` và `app.js` |
| `backend/tests/` | Kiểm thử API và các thành phần truy xuất. Bắt đầu với `test_local.py` |
| `data_pipeline/data/` | `articles.json` chứa nội dung theo khóa, `catalog.json` chứa thông tin văn bản. `test_queries.json` là bộ câu hỏi cho luồng chạy hàng loạt |
| `data_pipeline/data/processed/` | `vilaw_index.faiss` chứa chỉ mục vector. `vilaw_keys.json` xác định khóa tương ứng với từng hàng của chỉ mục |
| `docs/` | Hướng dẫn, sơ đồ thư mục và tài liệu trình bày trong `slides/` |
| `notebooks/ViLaw.ipynb` | Notebook chính chạy cục bộ trên CPU |
| `tests_data/holdout.json` | Câu hỏi và khóa điều dùng để đánh giá, giữ nguyên thứ tự |
| .models/v3/vilaw_e5/ | Adapter LoRA đã chọn bằng best.json, lịch sử và 3 checkpoint kèm SHA-256. Giữ cả thư mục |
| .models/v3/local-384.npz | Chỉ mục riêng cho 2.537 mục có thân bài, có thể dựng lại bằng local_v3 |
| local_runs/retrieval/ | Dữ liệu GreenNode, nhãn riêng, cấu hình Kaggle, dự đoán thô. Sao lưu riêng, tránh chia sẻ nhãn |
| results/ | Bàn giao, điểm cục bộ, khóa dữ liệu và chỉ số đánh giá V3 |
| data_pipeline/data/expanded/ | 215832.json và 215832.npz chứa 5 điều của Nghị định 293/2025/NĐ-CP |
| `data_pipeline/data/supplement/` | Cặp 179942.json và 179942.npz, giữ cùng nhau |
| `local_runs/` | Notebook Colab gốc, bản sao trước khi sửa và kết quả chạy thử |
| `results/` | Kết quả đánh giá mới. Đọc kèm mô tả tập câu hỏi và cách chấm của từng lần đo |
| `results/audit.json` | Kiểm tra chéo mã điều giữa train/dev/test (audit_split.py); 0 blocker, 2 warning rác mã dấu tiếng Việt |
| `results/rrf-top30.json` | Fusion RRF top-30 (BM25 top-50 + dense LoRA top-10, K=60) trên kho 61.425, có lát 70 câu luật chưa thấy. Chạy bằng `python -m backend.scripts.fusion_rrf` |

**Giữ đồng bộ bốn tệp dữ liệu** gồm `articles.json`, `catalog.json`, `vilaw_index.faiss` và `vilaw_keys.json`. Thứ tự khóa phải khớp với thứ tự vector. Khi bổ sung văn bản, dựng bộ mới ở thư mục khác rồi kiểm tra số mục, ánh xạ khóa, mã kiểm tra và nguồn trích trước khi thay bộ đang dùng. Thêm tệp vào kho thô không tự cập nhật câu trả lời.

## Các luồng xử lý và thử nghiệm cũ

Không cần chạy lại quy trình thu thập hoặc sinh hàng loạt để mở bản cục bộ khi đã có đủ dữ liệu và mô hình.

| Đường dẫn | Nội dung cần phân biệt |
|---|---|
| `data_pipeline/run_pipeline.py` | Điểm vào quy trình xây kho. `crawlers/` thu thập, `parsers/` tách điều, `builders/` ghép kho. `models/` định nghĩa cấu trúc dữ liệu văn bản và điều luật |
| `data_pipeline/repositories/`, `services/`, `utils/` | Các thành phần đọc ghi văn bản, quản lý danh mục và ghi nhật ký trong `data_pipeline/` |
| `data_pipeline/data/processed/json/` | Văn bản đã xử lý theo từng mã, hữu ích khi kiểm tra dữ liệu hoặc dựng lại kho |
| `data_pipeline/src/` | Mã chạy hàng loạt với Qwen. Luồng này có yêu cầu tài nguyên riêng |
| `data_pipeline/data/processed/embeddings_backup.npy` và `embeddings_done_idx.txt` | Vector trung gian và tiến độ tạo embedding. Giữ theo cặp nếu cần tiếp tục lần tạo chỉ mục cũ |
| `backend/data/raw/laws/` | Tài liệu pháp luật gốc dạng Word của luồng backend trước đây |
| `backend/datasets/` | Các tệp câu hỏi train, validation và thi. Kiểm tra trường nhãn trước khi dùng để chấm |
| `backend/scripts/` và `backend/app/` | Script nạp dữ liệu, tạo vector, sinh bài nộp và các mô-đun cũ như `rag/`, `parser/`, `evaluation/` |
| `backend/outputs/results.json` và `data_pipeline/data/processed/results.json` | Hai tệp cùng tên từ hai luồng khác nhau. Kết quả sinh sẵn không phải nhãn chuẩn để chấm chính mô hình |

## Khi chuyển sang máy khác

- **Sao lưu nguyên dự án** cùng thư mục ẩn `.models/`, mã nguồn, dữ liệu, chỉ mục, tài liệu và kết quả. Git có thể bỏ qua mô hình, một số dữ liệu và đầu ra. Giữ riêng bản gốc trong `D:\CV\ViLaw-R2AI` nếu cần đối chiếu bài dự thi.
- **Có thể tạo lại** môi trường `.venv/` từ Python 3.12, uv và `requirements-local.txt`. Các thư mục `__pycache__/`, `.pytest_cache/` và `.ruff_cache/` chỉ chứa dữ liệu tạm. V3 cần thêm requirements-v3.txt và cache hai mô hình như [hướng dẫn](KAGGLE-V3.md). Khi chuyển sang máy ngoại tuyến, chuẩn bị sẵn bộ cài thư viện.
- **Kiểm tra sau khi phục hồi** bằng cách chạy máy chủ, mở [trạng thái API](http://127.0.0.1:8787/health), đối chiếu số mục với máy cũ rồi thử một câu hỏi quen thuộc và kiểm tra văn bản nguồn. Trạng thái hiệu lực trong dữ liệu là thông tin tại thời điểm thu thập.
