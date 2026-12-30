> Tài liệu lịch sử. Xem [cách chạy hiện tại](RUN-LOCAL.md).

# ViLawGPT

> Hệ thống hỏi–đáp pháp luật Việt Nam dựa trên **Retrieval-Augmented Generation (RAG)**.  
> Dữ liệu thu thập từ [Cổng VBPL quốc gia](https://vbpl.vn).

---

## Mục lục

1. [Tổng quan sản phẩm](#1-tổng-quan-sản-phẩm)
2. [Mô hình sử dụng](#2-mô-hình-sử-dụng)
3. [Mã nguồn](#3-mã-nguồn)
4. [Yêu cầu hệ thống](#4-yêu-cầu-hệ-thống)
5. [Hướng dẫn cài đặt & chạy lại từ đầu](#5-hướng-dẫn-cài-đặt--chạy-lại-từ-đầu)
6. [Cấu hình hệ thống](#6-cấu-hình-hệ-thống)
7. [Dữ liệu](#7-dữ-liệu)
8. [API Endpoints](#8-api-endpoints)
9. [Đánh giá hệ thống](#9-đánh-giá-hệ-thống)
10. [Xử lý sự cố](#10-xử-lý-sự-cố)

---

## 1. Tổng quan sản phẩm

**ViLawGPT** là hệ thống hỏi–đáp pháp luật Việt Nam sử dụng kiến trúc RAG (Retrieval-Augmented Generation):

- Người dùng đặt câu hỏi bằng tiếng Việt tự nhiên.
- Hệ thống tìm kiếm ngữ nghĩa (semantic search) các điều luật liên quan trong corpus.
- LLM tổng hợp câu trả lời có trích dẫn số hiệu văn bản, điều khoản cụ thể.

**Luồng hoạt động:**

```
Câu hỏi → Embedding → Vector Search (FAISS/ChromaDB) → Top-K điều luật → LLM → Câu trả lời + Trích dẫn
```

---

## 2. Mô hình sử dụng

### 2.1. Embedding Models

| Mô hình | Nguồn (HuggingFace) | Sử dụng tại | Mô tả |
|---------|---------------------|-------------|-------|
| **BAAI/bge-m3** | [HuggingFace](https://huggingface.co/BAAI/bge-m3) | Backend API (`backend/`) | Multilingual BGE model, hỗ trợ 100+ ngôn ngữ, dense + sparse retrieval |
| **intfloat/multilingual-e5-base** | [HuggingFace](https://huggingface.co/intfloat/multilingual-e5-base) | Inference pipeline (`data_pipeline/src/`) | Multilingual E5 encoder, sử dụng prefix `"query: "` / `"passage: "` |

**Tải embedding model:**

```bash
# Tự động tải khi chạy lần đầu qua sentence-transformers
# Hoặc tải thủ công:
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-base')"
```

### 2.2. Large Language Models (LLM)

| Mô hình | Nguồn | Sử dụng tại | Mô tả |
|---------|-------|-------------|-------|
| **Google Gemini 2.5 Flash** | [Google AI](https://ai.google.dev/) | Backend API | Gọi qua API `google-generativeai` SDK, cần `GOOGLE_API_KEY` |
| **Qwen/Qwen2.5-7B-Instruct** | [HuggingFace](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Inference pipeline | Chạy local, cần GPU ≥ 16GB VRAM (float16) |

**Tải LLM (Qwen — chỉ cần cho inference pipeline):**

```bash
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct', trust_remote_code=True)
AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-7B-Instruct', trust_remote_code=True)
"
```

### 2.3. Checkpoint & Dữ liệu đã build sẵn

Các checkpoint/artifact đã được tính toán sẵn nằm trong repository:

| File | Đường dẫn | Kích thước | Mô tả |
|------|-----------|-----------|-------|
| FAISS Index | `data_pipeline/data/processed/vilaw_index.faiss` | ~7.8 MB | Vector index cho toàn bộ corpus điều luật |
| Embeddings | `data_pipeline/data/processed/embeddings_backup.npy` | ~7.8 MB | Ma trận embedding đã tính sẵn (multilingual-e5-base) |
| Keys mapping | `data_pipeline/data/processed/vilaw_keys.json` | ~32 KB | Ánh xạ index → article key |
| Corpus | `data_pipeline/data/articles.json` | ~4.9 MB | Toàn bộ điều luật đã tách (đầu vào RAG) |
| Catalog | `data_pipeline/data/catalog.json` | ~21 KB | Index metadata toàn bộ văn bản |
| Answers | `data_pipeline/data/processed/answers.json` | ~25 KB | Kết quả inference đã chạy |

**Tải checkpoint:**

> Checkpoint được bao gồm trực tiếp trong repository. Sau khi clone repo, các file trên đã sẵn sàng sử dụng.
>
> Nếu cần chia sẻ riêng, checkpoint có thể được tải tại:  
> 🔗 **[Link Google Drive / OneDrive]** *(cập nhật link chia sẻ tại đây)*

**Sử dụng checkpoint (không cần rebuild):**

```bash
cd data_pipeline

# Chạy inference trực tiếp bằng checkpoint có sẵn
python -m src.main
```

> **Lưu ý:** File `src/main.py` mặc định sử dụng đường dẫn Kaggle (`/kaggle/input/...`). Để chạy local, cần sửa biến `BASE` và `OUT` trong `src/main.py` (xem [Mục 5.4](#54-chạy-inference-pipeline-local)).

---

## 3. Mã nguồn

### 3.1. Cấu trúc dự án

```
ViLawGPT/
├── README.md                          # Tài liệu hướng dẫn (file này)
├── slides/
│   └── slide_thuyet_minh.tex          # Slide thuyết minh sản phẩm (LaTeX Beamer)
│
├── data_pipeline/                     # Thu thập, xử lý dữ liệu & Inference pipeline
│   ├── crawlers/
│   │   ├── vbpl_crawler.py            # Crawl HTML thô từ vbpl.vn (Playwright)
│   │   ├── vbpl_processor.py          # Parse HTML → JSON chuẩn hoá (BeautifulSoup)
│   │   └── vbpl_catalog.py            # Tạo catalog.json — index metadata
│   ├── parsers/
│   │   ├── article_parser.py          # Tách từng Điều từ HTML (class CSS prov-article)
│   │   └── build_articles.py          # Ghép header + nội dung → articles.json
│   ├── builders/
│   │   └── article_corpus_builder.py  # Build corpus dict {doc_id}_{dieu_id} → text
│   ├── models/
│   │   ├── document.py                # Dataclass VbplDocument
│   │   └── article.py                 # Dataclass Article
│   ├── repositories/
│   │   └── document_repository.py     # Load/iterate VbplDocument từ processed JSON
│   ├── services/
│   │   └── catalog_service.py         # Query catalog: get / search / stats
│   ├── utils/
│   │   └── logger.py                  # Logger dùng chung
│   ├── src/                           # ★ RAG Inference Pipeline (FAISS + Qwen)
│   │   ├── config.py                  # TOP_K=5, MAX_DOC_CHARS=1500, MAX_NEW_TOKENS=256
│   │   ├── main.py                    # Entry point — chạy toàn bộ pipeline
│   │   ├── loader.py                  # Load articles, catalog, test_queries
│   │   ├── index_builder.py           # Build FAISS index + embeddings
│   │   ├── retriever.py               # FaissRetriever — semantic search
│   │   ├── generator.py               # QwenGenerator — sinh câu trả lời
│   │   ├── pipeline.py                # RagPipeline — kết nối retriever + generator
│   │   ├── prompts.py                 # Prompt template tiếng Việt
│   │   ├── output_builder.py          # Format kết quả đầu ra
│   │   └── submit.py                  # Chạy batch submission + checkpointing
│   ├── data/                          # Dữ liệu
│   │   ├── raw/json/                  # ⚠️ Không track git — HTML thô (~150 MB)
│   │   ├── processed/json/            # JSON chuẩn hoá sau processor
│   │   ├── processed/vilaw_index.faiss     # ★ FAISS index checkpoint
│   │   ├── processed/embeddings_backup.npy # ★ Embeddings checkpoint
│   │   ├── processed/vilaw_keys.json       # ★ Keys mapping
│   │   ├── catalog.json               # Catalog metadata
│   │   ├── articles.json              # ★ Corpus điều luật (~4.9 MB)
│   │   └── test_queries.json          # Bộ câu hỏi test (~530 KB)
│   ├── run_pipeline.py                # Chạy toàn bộ data pipeline (4 bước)
│   └── requirements.txt               # Dependencies data pipeline
│
├── backend/                           # RAG Backend API (FastAPI)
│   ├── app/
│   │   ├── main.py                    # FastAPI application entry
│   │   ├── api/
│   │   │   ├── chat.py                # POST /api/chat — endpoint hỏi-đáp
│   │   │   └── health.py              # GET /health — health check
│   │   ├── rag/
│   │   │   ├── chunker.py             # Text chunking (RecursiveCharacterTextSplitter)
│   │   │   ├── embeddings.py          # Embedding wrapper (BGE-M3)
│   │   │   ├── generator.py           # LLM generator (Gemini)
│   │   │   ├── retriever.py           # Vector retriever
│   │   │   ├── reranker.py            # Cross-encoder reranker
│   │   │   ├── prompt_builder.py      # Prompt construction
│   │   │   ├── vector_store.py        # ChromaDB vector store
│   │   │   └── loader.py              # Document loader
│   │   ├── services/
│   │   │   └── qa_service.py          # QA service — orchestrate RAG pipeline
│   │   ├── core/
│   │   │   ├── config.py              # ★ Cấu hình trung tâm (Pydantic BaseSettings)
│   │   │   ├── constants.py           # Hằng số ứng dụng
│   │   │   └── logger.py              # Logger factory
│   │   ├── schemas/
│   │   │   ├── request.py             # Pydantic request schemas
│   │   │   └── response.py            # Pydantic response schemas
│   │   ├── parser/
│   │   │   ├── law_parser.py          # Parse tham chiếu luật
│   │   │   └── pdf_parser.py          # Parse file PDF
│   │   └── evaluation/
│   │       ├── qa_eval.py             # Đánh giá chất lượng QA
│   │       └── retrieval_eval.py      # Đánh giá retrieval (Precision, Recall, MRR)
│   ├── scripts/
│   │   ├── ingest.py                  # Đọc & chunk dữ liệu
│   │   ├── build_embeddings.py        # Tạo embedding vectors
│   │   ├── build_vector_db.py         # Build ChromaDB
│   │   └── generate_submission.py     # Tạo file submission
│   ├── data/
│   │   └── raw/laws/                  # Văn bản luật gốc (.doc, .pdf)
│   ├── datasets/
│   │   ├── train_questions.json       # Bộ câu hỏi huấn luyện
│   │   ├── validation_questions.json  # Bộ câu hỏi validation
│   │   └── competition_questions.json # Bộ câu hỏi thi
│   ├── tests/
│   │   ├── test_logger.py             # Test logger
│   │   ├── test_generator.py          # Test generator
│   │   ├── test_reranker.py           # Test reranker
│   │   └── test_retriever.py          # Test retriever
│   ├── outputs/                       # Kết quả inference
│   └── requirements.txt               # Dependencies backend
```

### 3.2. Danh sách thư viện & Dependencies

#### Data Pipeline (`data_pipeline/requirements.txt`)

| Thư viện | Vai trò |
|----------|---------|
| `beautifulsoup4` | Parse HTML văn bản pháp luật |
| `lxml` | HTML/XML parser backend |
| `requests` | HTTP requests |
| `tqdm` | Progress bar |
| `playwright` | Crawl web có JavaScript rendering (cần cài riêng) |

#### Inference Pipeline (thêm cho `data_pipeline/src/`)

| Thư viện | Vai trò |
|----------|---------|
| `sentence-transformers` | Encode text → embedding vector |
| `transformers` | Load & inference Qwen LLM |
| `torch` | PyTorch backend |
| `faiss-cpu` hoặc `faiss-gpu` | Vector similarity search |
| `numpy` | Xử lý ma trận embedding |

#### Backend API (`backend/requirements.txt`)

| Thư viện | Phiên bản | Vai trò |
|----------|-----------|---------|
| `fastapi` | latest | Web framework |
| `uvicorn[standard]` | latest | ASGI server |
| `langchain` | latest | RAG orchestration |
| `langchain-community` | latest | LangChain community integrations |
| `langchain-chroma` | latest | ChromaDB integration |
| `langchain-huggingface` | latest | HuggingFace embedding integration |
| `chromadb` | latest | Vector database |
| `sentence-transformers` | latest | Embedding models |
| `torch` | latest | PyTorch ML framework |
| `pypdf` | latest | PDF document processing |
| `google-generativeai` | latest | Google Gemini API |
| `python-dotenv` | latest | Environment variable management |
| `pydantic` | latest | Data validation |
| `pydantic-settings` | latest | Settings management |
| `tqdm` | latest | Progress bar |
| `pytest` | latest | Unit testing |
| `requests` | latest | HTTP client |

### 3.3. Tệp cấu hình

| File | Mô tả |
|------|-------|
| `backend/app/core/config.py` | Cấu hình trung tâm — embedding model, LLM, chunk size, ChromaDB path |
| `backend/app/core/constants.py` | Hằng số — default chunk size, supported extensions, log format |
| `data_pipeline/src/config.py` | Cấu hình inference — TOP_K, MAX_DOC_CHARS, MAX_NEW_TOKENS |
| `backend/.env` | **[CẦN TẠO]** Biến môi trường — `GOOGLE_API_KEY` |

---

## 4. Yêu cầu hệ thống

### Phần mềm

| Yêu cầu | Phiên bản tối thiểu |
|----------|---------------------|
| Python | 3.9+ |
| pip | 21.0+ |
| Git | 2.30+ |
| Node.js | 16+ *(chỉ cần nếu Playwright yêu cầu)* |

### Phần cứng

| Thành phần | Data Pipeline | Backend API | Inference (Qwen) |
|-----------|--------------|-------------|-------------------|
| RAM | 4 GB | 8 GB | 16 GB+ |
| GPU | Không cần | Khuyến nghị | **Bắt buộc** (≥16GB VRAM) |
| Disk | 2 GB | 2 GB | 20 GB (cho model weights) |
| Internet | Cần (crawl vbpl.vn) | Cần (Gemini API) | Cần (tải model lần đầu) |

### API Key

- **Google Gemini API Key** — Lấy tại [Google AI Studio](https://aistudio.google.com/apikey)

---

## 5. Hướng dẫn cài đặt & chạy lại từ đầu

### 5.1. Clone repository

```bash
git clone <repository-url>
cd ViLawGPT
```

### 5.2. Chạy Data Pipeline (thu thập & xử lý dữ liệu)

```bash
cd data_pipeline

# Cài dependencies
pip install -r requirements.txt

# Cài Playwright + Chromium browser (chỉ cần 1 lần)
pip install playwright
playwright install chromium
```

**Chạy từng bước:**

```bash
# Bước 1 — Crawl HTML thô từ vbpl.vn
# (Dùng Playwright mở Chromium, crawl 3 tab/văn bản)
python -m crawlers.vbpl_crawler

# Bước 2 — Parse HTML → JSON chuẩn hoá
# (Trích xuất metadata, nội dung bằng BeautifulSoup)
python -m crawlers.vbpl_processor

# Bước 3 — Tạo catalog index
# (File index nhẹ cho tra cứu nhanh)
python -m crawlers.vbpl_catalog

# Bước 4 — Tạo corpus điều luật
# (Tách từng Điều, ghép header văn bản)
python -m parsers.build_articles
```

**Hoặc chạy toàn bộ 4 bước bằng 1 lệnh:**

```bash
python run_pipeline.py
```

> **Kết quả:** File `data/articles.json` (~4.9 MB) — corpus sẵn sàng cho RAG.

**Thêm văn bản mới vào corpus:**

1. Tìm document ID trên vbpl.vn (trong URL: `https://vbpl.vn/van-ban/chi-tiet/--{ID}`)
2. Thêm ID vào danh sách `DOCUMENT_IDS` trong `crawlers/vbpl_crawler.py`
3. Chạy lại pipeline

### 5.3. Chạy Backend API Server

```bash
cd backend

# Cài dependencies
pip install -r requirements.txt
```

**Tạo file `.env`:**

```bash
# Tạo file backend/.env với nội dung:
GOOGLE_API_KEY=your-google-gemini-api-key-here
```

**Build vector database:**

```bash
# Ingest dữ liệu & tạo chunks
python -m scripts.ingest

# Tạo embedding vectors & lưu vào ChromaDB
python -m scripts.build_vector_db
```

**Khởi động server:**

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Kiểm tra:**

```bash
# Health check
curl http://localhost:8000/health

# Gửi câu hỏi
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Doanh nghiệp cần bao nhiêu vốn để thành lập?"}'
```

> **API docs tự động:** Truy cập `http://localhost:8000/docs` (Swagger UI)

### 5.4. Chạy Inference Pipeline (local)

Pipeline inference sử dụng FAISS + Qwen 2.5-7B, thiết kế chạy trên Kaggle nhưng có thể chạy local.

**Cài thêm dependencies:**

```bash
cd data_pipeline
pip install sentence-transformers transformers torch faiss-cpu numpy
```

**Sửa đường dẫn trong `src/main.py`:**

```python
# Thay đổi 2 dòng sau cho phù hợp local:
BASE = "./data"          # Thay vì "/kaggle/input/..."
OUT  = "./data/processed"  # Thay vì "/kaggle/working"
```

**Chạy:**

```bash
python -m src.main
```

> **Yêu cầu:** GPU ≥ 16GB VRAM (Qwen 2.5-7B chạy float16).  
> **Kết quả:** File `data/processed/answers.json`.

**Sử dụng checkpoint có sẵn (bỏ qua bước build embedding):**

Nếu đã có sẵn file `vilaw_index.faiss` và `embeddings_backup.npy`, pipeline sẽ tự động load thay vì build lại.

---

## 6. Cấu hình hệ thống

### 6.1. Backend config (`backend/app/core/config.py`)

| Tham số | Giá trị mặc định | Mô tả |
|---------|-------------------|-------|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Mô hình embedding |
| `LLM_MODEL` | `gemini-2.5-flash` | Mô hình LLM |
| `GOOGLE_API_KEY` | *(bắt buộc)* | API key Gemini |
| `TOP_K` | `5` | Số điều luật trả về |
| `CHUNK_SIZE` | `500` | Kích thước chunk (tokens) |
| `CHUNK_OVERLAP` | `100` | Overlap giữa chunks |
| `CHROMA_COLLECTION_NAME` | `vilawgpt` | Tên collection ChromaDB |
| `CHROMA_DB_PATH` | `data/vector_store/chroma_db` | Đường dẫn ChromaDB |
| `ENV` | `development` | Môi trường |
| `DEBUG` | `True` | Debug mode |

Tất cả tham số có thể override qua file `.env` hoặc biến môi trường.

### 6.2. Inference config (`data_pipeline/src/config.py`)

| Tham số | Giá trị | Mô tả |
|---------|---------|-------|
| `TOP_K` | `5` | Số kết quả retrieval |
| `MAX_DOC_CHARS` | `1500` | Giới hạn ký tự mỗi document trong context |
| `MAX_NEW_TOKENS` | `256` | Số token tối đa LLM sinh ra |

### 6.3. Cấu hình LLM (Qwen)

| Tham số | Giá trị | Mô tả |
|---------|---------|-------|
| `max_input_tokens` | `3072` | Giới hạn input tokens |
| `max_new_tokens` | `256` | Giới hạn output tokens |
| `do_sample` | `False` | Greedy decoding (deterministic) |
| `torch_dtype` | `float16` | Độ chính xác (giảm VRAM) |
| `device_map` | `auto` | Tự động phân bổ GPU |

---

## 7. Dữ liệu

### 7.1. Nguồn dữ liệu

Dữ liệu thu thập từ **Cổng thông tin điện tử pháp luật quốc gia** — [https://vbpl.vn](https://vbpl.vn)

### 7.2. Các nhóm văn bản trong corpus

| Nhóm | Văn bản |
|------|---------|
| Luật Doanh nghiệp | Luật DN 2020 và các sửa đổi |
| Bộ luật Lao động | BLLĐ 2019 và các nghị định liên quan |
| Bộ luật Dân sự | BLDS 2015 và các sửa đổi |
| Luật Thuế GTGT | Luật 2024 và các văn bản hướng dẫn |
| Luật Thuế TNDN | Luật hiện hành |
| Luật Thuế TNCN | Luật hiện hành và các sửa đổi |
| Hỗ trợ DNNVV | Luật hỗ trợ doanh nghiệp nhỏ và vừa |
| Luật Quản lý thuế | Văn bản hiện hành |
| Luật Sở hữu trí tuệ | Văn bản hiện hành |
| Luật Phá sản | Văn bản hiện hành |

### 7.3. Văn bản luật gốc (`backend/data/raw/laws/`)

| File | Mô tả |
|------|-------|
| `88_2015_QH13_298369.doc` | Bộ luật Dân sự 2015 |
| `41_2024_QH15_557190.doc` | Luật Thuế GTGT 2024 |
| `67_2025_QH15_580594.doc` | Văn bản luật 2025 |
| `108_2025_QH15_675268.doc` | Văn bản luật 2025 |
| `143_2025_QH15_681550.doc` | Văn bản luật 2025 |
| `09_2026_QH16_703956.doc` | Văn bản luật 2026 |
| `VanBanGoc_67qh.signed.pdf` | Bản gốc có chữ ký số |
| `VanBanGoc_68qh.signed.pdf` | Bản gốc có chữ ký số |
| `VanBanGoc_76.2025.QH15.pdf` | Bản gốc có chữ ký số |
| `VanBanGoc_Luật doanh nghiệp sđ.pdf` | Luật DN sửa đổi |

### 7.4. Bộ câu hỏi đánh giá (`backend/datasets/`)

| File | Mô tả |
|------|-------|
| `train_questions.json` | Bộ câu hỏi huấn luyện |
| `validation_questions.json` | Bộ câu hỏi validation |
| `competition_questions.json` | Bộ câu hỏi thi đấu |
| `data_pipeline/data/test_queries.json` | Bộ câu hỏi test (~530 KB) |

### 7.5. Định dạng dữ liệu

**Corpus (`articles.json`):** JSON dictionary

```json
{
  "179095_1": "59/2020/QH14\nLuật Doanh nghiệp\nĐiều 1. Phạm vi điều chỉnh\n...",
  "179095_2": "59/2020/QH14\nLuật Doanh nghiệp\nĐiều 2. Đối tượng áp dụng\n..."
}
```

- **Key:** `{document_id}_{article_number}` (ví dụ: `179095_1`)
- **Value:** `{số_hiệu}\n{tên_văn_bản}\n{nội_dung_điều}`

---

## 8. API Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| `GET` | `/health` | Kiểm tra trạng thái server |
| `POST` | `/api/chat` | Gửi câu hỏi, nhận câu trả lời kèm trích dẫn |
| `GET` | `/docs` | Swagger UI — API documentation tự động |
| `GET` | `/redoc` | ReDoc — API documentation |

### Ví dụ sử dụng

**Request:**

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Điều kiện thành lập doanh nghiệp là gì?"
  }'
```

**Response:**

```json
{
  "answer": "Theo Điều 17 Luật Doanh nghiệp 2020 (59/2020/QH14)...",
  "sources": [
    {
      "document": "59/2020/QH14 - Luật Doanh nghiệp",
      "article": "Điều 17"
    }
  ]
}
```

---

## 9. Đánh giá hệ thống

### Metrics Retrieval

- **Precision@K** — Tỷ lệ kết quả đúng trong Top-K
- **Recall@K** — Tỷ lệ kết quả đúng được tìm thấy
- **MRR** (Mean Reciprocal Rank) — Vị trí trung bình của kết quả đúng đầu tiên
- **Hit Rate** — Tỷ lệ câu hỏi có ít nhất 1 kết quả đúng trong Top-K

### Metrics QA

- **Faithfulness** — Câu trả lời có trung thực với context không?
- **Relevance** — Câu trả lời có liên quan đến câu hỏi không?
- **Correctness** — Câu trả lời có chính xác không?

### Chạy đánh giá

```bash
cd backend

# Chạy unit tests
pytest tests/ -v

# Chạy đánh giá retrieval
python -m app.evaluation.retrieval_eval

# Chạy đánh giá QA
python -m app.evaluation.qa_eval
```

---

## 10. Xử lý sự cố

### Lỗi thường gặp

| Lỗi | Nguyên nhân | Giải pháp |
|-----|-------------|-----------|
| `GOOGLE_API_KEY not set` | Chưa tạo file `.env` | Tạo `backend/.env` với `GOOGLE_API_KEY=...` |
| `playwright._impl._errors.Error` | Chưa cài Chromium | Chạy `playwright install chromium` |
| `torch.cuda.OutOfMemoryError` | GPU không đủ VRAM | Dùng `faiss-cpu` thay `faiss-gpu`, hoặc dùng GPU ≥ 16GB |
| `ModuleNotFoundError` | Thiếu dependency | Chạy `pip install -r requirements.txt` |
| `FileNotFoundError: articles.json` | Chưa chạy data pipeline | Chạy `python run_pipeline.py` hoặc dùng file có sẵn |
| `Connection refused (port 8000)` | Server chưa start | Chạy `uvicorn app.main:app --reload` |

### Tái tạo từ đầu (full reproduce)

```bash
# 1. Clone & cài đặt
git clone <repository-url>
cd ViLawGPT

# 2. Data pipeline
cd data_pipeline
pip install -r requirements.txt
pip install playwright && playwright install chromium
python run_pipeline.py

# 3. Backend
cd ../backend
pip install -r requirements.txt
echo "GOOGLE_API_KEY=your-key-here" > .env
python -m scripts.ingest
python -m scripts.build_vector_db

# 4. Start
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 5. Test
curl http://localhost:8000/health
pytest tests/ -v
```

---

## License

*(Cập nhật thông tin license tại đây)*

---

> **ViLawGPT** — Hệ thống hỏi–đáp pháp luật Việt Nam dựa trên RAG  
> Nhóm phát triển ViLawGPT
