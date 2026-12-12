# mGTE trên MuPLeR: thiết kế (ngắn)

Ngày: 2026-12-12. Branch: `mgte-mupler` (tách từ `main` sau khi merge `mgte-pipeline`).

## 1. Mục đích
Chạy thử pipeline mGTE đã build (spec `2026-12-03-mgte-pipeline-design.md`) trên một dataset khác là **MuPLeR-retrieval** để xem model hoạt động ra sao ngoài MLDR. **Không tối ưu hay chỉnh tham số nào**: dùng nguyên model, checkpoint, cách encode/sparse/hybrid/rerank và các giá trị đã chốt trên MLDR.

## 2. Dataset
- `eherra/MuPLeR-retrieval` @ `5b011e904f56d91e6ee8855000f4496bacf0d0b5` (HF, parquet, EUPL-1.2).
- Văn bản pháp luật EU (DGT-Acquis). 14 ngôn ngữ: el en es fi fr it lt lv nl pl pt sk sl sv.
- Mỗi ngôn ngữ có 10.000 passage, mỗi passage 60–150 từ (fr: 408–1109 ký tự), cột `title` rỗng toàn bộ. Có 200 query sinh bằng LLM; qrels có đúng 1 passage liên quan mỗi query, score 1.
- **Chỉ có split `test`, không có dev.**
- Doc id là số (`"1"`…`"10000"`), query id là UUID.

## 3. Mục tiêu / không làm
- **Làm:** truy hồi riêng từng ngôn ngữ cho cả 14 ngôn ngữ. Ở chế độ MuPLeR, stage search chỉ sinh **`dense`, `sparse_id`, `hybrid_id`**, cộng `rerank_id` (rerank top-100 của `hybrid_id`). Chấm nDCG@10, Recall@10, Recall@100, MRR@10 bằng `evaluate_document_rankings` (không sửa).
- **Biến thể báo cáo:** `dense`, `sparse_id`, `hybrid_id`, `rerank_id`. Đây là cặp `_id` đã chọn làm bản chính trên MLDR. Người dùng chốt: `hybrid`, `hybrid_q` không dùng. `sparse`, `sparse_q` cũng bỏ vì chúng chỉ đi kèm hai hybrid đó (quyết định của builder).
- **Không làm:**
  - không truy hồi chéo ngôn ngữ;
  - không chọn hay tinh chỉnh w;
  - không so với paper (paper mGTE không có MuPLeR);
  - không sửa `clean_data/` và các thư mục ngoài `mgte/`;
  - không đổi kết quả hay hành vi của pipeline MLDR.

## 4. Các cách đã cân nhắc (xử lý thiếu dev)
- **A. Dùng lại w đã chọn trên dev của MLDR, cố định cho mọi ngôn ngữ (ĐÃ CHỌN).** Không tối ưu gì thêm, đúng ý "dùng y nguyên". Phải sửa code nhỏ để chạy không cần dev.
- B. Chỉ chạy dense và sparse. Không cần sửa phần search nhưng mất hybrid và rerank.
- C. Lấy test giả làm dev. Bị loại vì như vậy là chọn w theo test.

## 5. Thiết kế
**5.1. Chuyển dữ liệu: `mgte/mupler.py` (mới).** Script tự chứa (chỉ stdlib + pandas/pyarrow, không import `mgte.*`) vì đọc dữ liệu tải từ ngoài phải chạy bằng `python -I`, mà `-I` bao gồm `-P` nên `-m mgte.mupler` không tìm thấy package. Chạy theo đường dẫn: `python -I mgte/mupler.py --src <thư mục snapshot HF> --out <data dir> [--langs ...]` (mặc định 14 ngôn ngữ). Test vẫn import bình thường. Script đọc `{lang}-corpus|queries|qrels/test-*.parquet` và ghi ra đúng định dạng `clean_data` mà pipeline đang đọc:
- `corpus.jsonl`: `{"docid": "doc-{lang}-{id}", "text": text}`. Dùng nguyên `text`, bỏ qua `title` vì cột này rỗng.
- `test.jsonl`: `{"query_id": "q-{lang}-{uuid}", "query": text}`.
- `qrels/qrels.mldr-v1.0-{lang}-test.tsv`: `qid\tQ0\tdocid\tscore`. Giữ tên file theo mẫu mà hàm chấm (chép nguyên văn) yêu cầu.
- Không tạo `dev.jsonl`.
- `source.json`: repo, revision và số dòng của từng ngôn ngữ.
- Script kiểm tra: mọi docid/qid trong qrels đều có trong corpus/queries, và mỗi ngôn ngữ có 10.000 doc, 200 query. Sai thì raise.
- Logic chuyển đổi tách khỏi phần đọc parquet để test local trên fixture nhỏ (local có sẵn pandas 3.0.6, pyarrow 26).

**5.2. Cờ `--no-dev` trong `mgte/run.py`.**
- Mặc định tắt, khi đó hành vi MLDR giữ nguyên từng byte.
- Khi bật: `encode` chỉ encode corpus và test, không đòi dev. `search` chỉ xử lý test, chỉ tính `dense`, `sparse_id`, `hybrid_id` và **không gọi `select_w`**. `hybrid_id` dùng w cố định `0.001`, ghi thành một hằng số trong `config.py`. Đây là w mà cả fr/hi/ko chọn trên dev của MLDR (`mgte/results/w_selection_id.json`). Có test khẳng định hằng số khớp với file đó.
- Khi bật cờ chỉ ghi `w_selection_id.json`, dạng `{"w": 0.001, "fixed": true, "source": "MLDR dev"}` cho từng ngôn ngữ. Meta của run `hybrid_id` vẫn có `w`.
- `rerank` vốn chỉ chạy trên test nên không đổi. Nguồn ứng viên dùng `--rerank-source hybrid_id` (variant `rerank_id`). Nếu chọn `hybrid` thì báo lỗi thiếu run như hiện tại, vì chế độ này không sinh run `hybrid`.

**5.3. Bảng kết quả: `write_results` trong `mgte/evaluate.py`.**
- Ngôn ngữ lấy từ các row thật: giữ thứ tự fr/hi/ko trước, các ngôn ngữ khác xếp theo alphabet.
- Thêm tham số kiểu `compare_paper` cho `write_results`. `run.py` truyền `False` khi bật `--no-dev`: MuPLeR không ghi "(paper …)" ở **mọi** cột, kể cả fr. Nếu chỉ tra theo cặp variant/lang thì cột MuPLeR fr sẽ in nhầm số MLDR Table 18. Có test: row `lang="fr"` ở chế độ MuPLeR không chứa "paper".
- Output của MLDR phải y như cũ (có test so sánh).
- `evaluate_document_rankings` không đổi.

**5.4. Chạy.**
- Tải snapshot: `huggingface-cli download eherra/MuPLeR-retrieval --repo-type dataset --revision 5b011e9… --local-dir …`.
- Chạy `python -I mgte/mupler.py …`, rồi upload data dir lên Kaggle.
- Chạy `sanity` → `encode --no-dev` → `search --no-dev` → `rerank --no-dev --rerank-source hybrid_id` với `--langs` đủ 14 ngôn ngữ.
- Dùng work dir mới, tách khỏi MLDR.
- Notebook thêm biến `NO_DEV` để truyền cờ.
- Ước lượng: passage ngắn nên encode 140k passage và rerank 280k cặp đều nhanh hơn MLDR nhiều.
- Lệnh tải và chạy GPU do người dùng tự chạy.

**5.5. Lưu kết quả.** Lưu vào `mgte/results_mupler/`, cùng cấu trúc với `mgte/results/`, kèm meta: SHA model, version transformers/torch, GPU, và `source.json` của dataset.

## 6. Ràng buộc giữ nguyên
`max_length=8192` truyền tường minh, fp16 + SDPA, CLS + L2 cho dense, sparse theo `gte_embedding.py` (và `_id`), top-100, ghi cache nguyên tử, không import torch ở module level, TDD với `pytest mgte/tests`.

## 7. Để builder tự quyết
Tên hàm và hàm phụ trong `mupler.py`; cách truyền `no_dev` (field của `Config` hay tham số của stage); nội dung chi tiết README mục MuPLeR.
