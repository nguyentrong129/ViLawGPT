# Nguồn đánh giá truy xuất điều luật tiếng Việt

## GreenNode và dữ liệu Zalo AI Challenge 2021

[Thẻ GreenNode](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn/blob/12d76d4d04b94ceada970fcfbe7fec20bfa97389/README.md) ghi giấy phép **MIT**, tác vụ truy xuất văn bản và kho gồm 61.425 mục. Con số kho lấy từ thẻ. Khi phân phối lại, kiểm tra riêng điều kiện của nguồn gốc và giữ thông báo giấy phép phù hợp. Không suy rộng giấy phép này cho kho dự thi ViLaw hay các mô hình.

Đối chiếu trực tiếp các tệp JSONL công khai tại phiên bản `12d76d4d04b94ceada970fcfbe7fec20bfa97389` và cấu hình truy vấn trên Hugging Face cho kết quả sau. Một `qid` là mã câu hỏi. Một dòng nhãn là một cặp câu hỏi và điều luật.

| Nguồn | Số dòng | Số qid duy nhất | Cách dùng |
|---|---:|---:|---|
| [queries.jsonl](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn/resolve/12d76d4d04b94ceada970fcfbe7fec20bfa97389/queries.jsonl) | 3.298 | 3.196 | Lấy trường `_id` và `text`. Có đủ nội dung cho toàn bộ qid train và test |
| [qrels/train.jsonl](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn/resolve/12d76d4d04b94ceada970fcfbe7fec20bfa97389/qrels/train.jsonl) | 2.505 | 2.432 | Nhãn train, tất cả có `score=1` |
| [qrels/test.jsonl](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn/resolve/12d76d4d04b94ceada970fcfbe7fec20bfa97389/qrels/test.jsonl) | 793 | 788 | Nhãn test, tất cả có `score=1` |
| [Viewer queries/test](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn/viewer/queries/test) | 818 | 788 | Trường `id` trùng tập qid test. Nếu cần câu hỏi train, đọc JSONL ở dòng đầu |

**Có 24 qid chung giữa train và test.** Nhóm này có 25 cặp trong mỗi tệp nhãn. Không có cặp `(query-id, corpus-id)` trùng giữa hai tệp. Chia theo dòng có thể đưa cùng câu hỏi vào hai tập với các điều luật khác nhau. Trong JSONL truy vấn, các dòng cùng mã đều có cùng nội dung.

## Cách chấm và diễn giải

1. Ghép theo mã, gom các `corpus-id` thành tập điều liên quan cho từng câu. Kiểm tra mọi mã điều có trong kho đang tra cứu. Nếu chỉ tra cứu trên một tập con, công bố số câu bị thiếu nhãn trong kho và quy tắc xử lý.
2. Để giữ nguyên nhãn test GreenNode, dành cả 788 qid cho test và loại 24 qid chung khỏi train trước khi tạo validation. Còn 2.408 qid train, tương ứng 2.480 cặp. Dùng đúng 793 cặp test nếu báo điểm theo tệp gốc. Nhãn test của 24 câu chung chỉ bao gồm một phần các điều đã biết.
3. Một phương án khác là cách ly 24 qid khỏi cả hai tập. Khi đó test còn 764 câu, 768 cặp. Ghi rõ đây là biến thể đã lọc. Nếu chỉ lấy mẫu, báo kích thước, cách chọn mẫu và hạt giống ngẫu nhiên.
4. Khóa cách chọn cấu hình trên validation. Với từng câu, Recall@k là tỷ lệ điều đúng xuất hiện trong k kết quả đầu, Hit@k cho biết có ít nhất một điều đúng, MRR@k lấy nghịch đảo vị trí đúng đầu tiên hoặc 0 nếu không tìm thấy. Lấy trung bình theo qid, tính mỗi câu một lần.

Kết quả này đo **khả năng tìm điều luật theo nhãn của bộ dữ liệu**. Chưa thể suy ra tỷ lệ trả lời đúng của chatbot, hiệu lực văn bản hiện tại hay thứ hạng trên bảng thi Zalo. Điểm trên kho GreenNode và điểm trên dữ liệu ViLaw phải trình bày riêng.

## Đối chiếu nghiên cứu

Nguyen và Le trong [Building an Efficient Retriever System with Limited Resources, trang 7](https://users.soict.hust.edu.vn/huonglt/ICTA_2023_138_final.pdf#page=7) chia 3.196 câu công khai thành 2.400 câu train, 350 câu validation và 446 câu test. Sau loại trùng, kho của họ còn 60.830 đoạn. Khác biệt về tập câu hỏi và kho ứng viên khiến điểm trong bài không thể so trực tiếp với điểm GreenNode ở trên. Có thể thử chọn mẫu âm khó từ các điều xếp hạng cao trên train, sau đó đo lại với cùng tập ứng viên và cùng k.
