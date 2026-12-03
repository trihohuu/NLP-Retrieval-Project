# Thí nghiệm retrieval với BGE-M3

## Mục tiêu và phạm vi

So sánh dense, learned sparse và dense+sparse từ checkpoint BAAI/bge-m3 trên dữ liệu MLDR của nhóm. Chỉ chạy inference với đầu ra dense và sparse, tắt ColBERT. Mọi mã, môi trường, cấu hình, cache và kết quả riêng của model nằm dưới bge_m3/. Đọc dữ liệu chung từ clean_data/. Phạm vi báo cáo là corpus và ba ngôn ngữ trong repo.

## Hai phương án đã cân nhắc

Cộng điểm giữ được độ chênh điểm giữa các tài liệu và là cách nhóm chọn để bám sát paper. RRF dễ kết hợp hai thang điểm nhưng chỉ dùng vị trí trong từng danh sách. Chế độ chính cố định hệ số dense và sparse bằng 1 theo tổng điểm của tác giả. Nếu khảo sát trọng số khác, chọn trên dev và báo cáo riêng.

## Mã hóa và xếp hạng

Đọc docid và text từ corpus.jsonl, query_id và query từ dev.jsonl và test.jsonl. Tìm trong toàn bộ tài liệu cùng ngôn ngữ, nhận diện fr, hi, ko theo ID. Qrels chỉ phục vụ đánh giá. Kiểm tra ID trùng, ID thiếu và độ phủ qrels trước khi chạy dài.

Dùng BGEM3FlagModel để lấy dense_vecs và lexical_weights trong cùng lượt encode. Mỗi docid là một tài liệu, giới hạn 8192 token kể cả token đặc biệt theo cấu hình tài liệu MLDR. Đề xuất cùng giới hạn cho query để tránh cắt sớm. Chạy theo batch phù hợp bộ nhớ và tái sử dụng biểu diễn corpus giữa dev và test. Khi đổi revision, dữ liệu hoặc cấu hình encode thì xây lại cache tương ứng.

Dense dùng tích vô hướng của hai vector đã chuẩn hóa. Sparse cộng tích trọng số trên các token ID chung. Mỗi nhánh lấy tối đa 1000 ứng viên cho từng query. Gộp hai danh sách theo docid, tính đủ hai điểm gốc cho mọi ứng viên rồi xếp theo tổng. Với điểm bằng nhau, ưu tiên docid tăng dần. Xuất top 100 riêng cho cả ba chế độ.

## Đầu ra và kiểm chứng

Lưu mapping query_id sang danh sách docid theo hạng, tách theo mode, split và ngôn ngữ, tương thích với evaluate_document_rankings trong notebook chung. Báo cáo nDCG@10 chính, kèm Recall@10, Recall@100 và MRR@10 trên thang 0–100. Trình bày từng ngôn ngữ và trung bình đều ba ngôn ngữ. Lưu revision checkpoint, cấu hình, phiên bản thư viện và thông tin corpus để đối chiếu kết quả với teammate.

Trước lượt đầy đủ, kiểm tra trên tập nhỏ rằng điểm từng nhánh khớp phép tính trực tiếp, hybrid cộng đúng cả hai điểm kể cả tài liệu chỉ vào top 1000 của một nhánh, và ranking chấm được bằng notebook chung. Người triển khai chọn batch size, kích thước khối chấm điểm và định dạng lưu cache theo phần cứng.

Nguồn phương pháp là [mục 3.2, chú thích 7 và bảng 4 của paper](https://arxiv.org/html/2402.03216v3).
