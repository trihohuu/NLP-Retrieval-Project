# Thiết kế: Pipeline retrieval mGTE (dùng checkpoint của tác giả)

*Ngày: 2026-12-03 · Thư mục: `mgte/`*

## 1. Mục đích và lý do

Dựng pipeline retrieval cho **mGTE** (Zhang et al., EMNLP 2024 Industry, "mGTE: Generalized Long-Context Text Representation and Reranking Models for Multilingual Text Retrieval") trên dữ liệu MLDR fr/hi/ko của nhóm. **Không train**: chỉ dùng checkpoint tác giả công bố. Kết quả dùng để **đối chiếu với một model khác** do teammate xây dựng; đồng thời giảng viên yêu cầu **reproduce lại paper**, nên cấu hình **bám sát paper** càng nhiều càng tốt (số của paper là mốc tham khảo, không phải điều kiện đạt/không đạt) và kết quả phải xuất ra dạng so sánh được (run file + bảng metric theo cùng hàm chấm của nhóm).

Pipeline đặt trong thư mục riêng `mgte/` để không ảnh hưởng/không bị ảnh hưởng bởi phần của teammate.

## 2. Mục tiêu / Không phải mục tiêu / Phản mục tiêu

**Mục tiêu**
- Chạy 4 biến thể như Table 18 của paper: **Dense**, **Sparse**, **Dense+Sparse**, **Dense+Sparse → Reranker**.
- Chấm nDCG@10 (chính), Recall@10, Recall@100, MRR@10 cho từng ngôn ngữ fr/hi/ko.
- Xuất run file của từng biến thể × ngôn ngữ × split để đối chiếu với model khác.
- Đặt số của paper (Table 18, cột fr/hi/ko) cạnh kết quả của mình.
- Chạy được trên **Kaggle** (2×T4 16GB), mỗi lần chạy dưới giới hạn phiên ~12 giờ, chạy tiếp được nếu bị ngắt.

**Không phải mục tiêu**
- Train/fine-tune, tối ưu tốc độ kiểu xFormers/unpadding như paper (Table 6).
- Các benchmark khác trong paper (MIRACL, MKQA, BEIR, LoCo, MTEB).
- Matryoshka (cắt chiều embedding): dùng đủ 768 chiều.

**Phản mục tiêu** (kỹ thuật chạy được nhưng vẫn là thất bại)
- Số liệu sai lệch vì lỗi im lặng: head sparse/reranker không load được và bị khởi tạo ngẫu nhiên; văn bản bị cắt ngắn hơn 8192 token do default của thư viện.
- Chọn trọng số sparse bằng cách nhìn kết quả test.
- Sửa `src/`, `notebooks/` dùng chung hoặc `loadDF_and_gradeYpred.ipynb`.
- So sánh với cột "Avg" 13 ngôn ngữ của paper (không cùng tập ngôn ngữ).

## 3. Bối cảnh và ràng buộc

**Dữ liệu** (`clean_data/`, đọc-only):
- `corpus.jsonl`: 19,982 docs `{docid, text}`, gộp 3 ngôn ngữ; tiền tố docid cho biết ngôn ngữ (`doc-fr-…`, `doc-hi-…`, `doc-ko-…`). fr 10,000 · hi 3,806 · ko 6,176 — trùng kích thước corpus MLDR gốc. Văn bản dài: trung vị ~21k ký tự, p90 ~53k → phần lớn chạm trần 8192 token.
- `dev.jsonl`, `test.jsonl`: mỗi split 200 query/ngôn ngữ `{query_id, query, positive_passages, negative_passages}`. Tiền tố query_id cho biết ngôn ngữ (`q-fr-…`).
- `qrels/qrels.mldr-v1.0-{fr,hi,ko}-{dev,test}.tsv` (TREC format).
- `train.jsonl`: không dùng.
- `corpus.jsonl` (746MB) lưu bằng Git LFS.

**Hàm chấm của nhóm**: `evaluate_document_rankings(ranked_document_identifiers_by_query, language_code, query_split, qrels_dir)` trong `loadDF_and_gradeYpred.ipynb`. Nhận `{query_id: [docid, …]}` (không trùng docid), chấm trên top-100; báo lỗi nếu có query không thuộc qrels của ngôn ngữ/split đó.

**Model** (HuggingFace):
- `Alibaba-NLP/gte-multilingual-base` — TRM: dense = vector CLS (768, L2-normalize); sparse = ReLU(logits của head token-classification) cho mỗi token. Helper chính thức: `scripts/gte_embedding.py` (`GTEEmbeddidng`).
- `Alibaba-NLP/gte-multilingual-reranker-base` — cross-encoder, `AutoModelForSequenceClassification`, điểm = logit.
- Repo model được cập nhật gần đây (2026-11): từ `transformers>=5.18.0` model chạy native (không cần `trust_remote_code`); code cũ chỉ còn qua revision (`9bbca17` cho base, `8215cf0` cho reranker).

**Môi trường**: **Kaggle Notebooks**, GPU 2×T4 16GB (không có bf16, không FlashAttention-2 → fp16 + SDPA). Quota khoảng 30 giờ GPU/tuần, mỗi phiên tối đa khoảng 12 giờ (số liệu từ nguồn bên thứ ba, Kaggle không công bố chính thức). Chạy bằng "Save & Run All" (chạy nền, output lưu ở `/kaggle/working` khi chạy xong).

## 4. Các cách tiếp cận đã cân nhắc

| | Cách | Đánh đổi |
|---|---|---|
| A | Gói hết vào 1–2 notebook | Mở là chạy, nhưng khó chạy lại từng phần, khó test, diff git khó đọc |
| **B (đã chọn)** | Module Python trong `mgte/` + notebook điều khiển trên Kaggle | Thêm vài file, nhưng mỗi bước có cache riêng, chạy tiếp được sau khi bị ngắt, thử trọng số sparse không cần encode lại, test nhanh được ở local |

Người dùng chọn **B**. Nơi chạy: **Kaggle** (người dùng chọn, sau khi cân nhắc laptop RTX 3070 8GB, Colab và server A100; Kaggle có quota rõ ràng hơn Colab miễn phí và có chạy nền).

## 5. Thiết kế (phần đã chốt)

### 5.1 Cấu trúc thư mục
```
mgte/
  README.md            # cách chạy trên Kaggle, kết quả, phiên bản đã pin
  requirements.txt     # riêng cho mgte, pin phiên bản
  config.py            # mọi tham số (model, revision, max_length=8192, top-k, w, đường dẫn)
  data.py              # đọc corpus/query, tách theo ngôn ngữ
  encode.py            # encode dense + sparse, cache theo chunk
  search.py            # dense, sparse, dense+sparse (+ chọn w trên dev)
  rerank.py            # rerank top-100, cache theo chunk query
  evaluate.py          # bản sao hàm chấm của nhóm + kẻ bảng so với paper
  sanity_check.py      # cổng kiểm tra trước khi chạy lớn (mục 5.2)
  notebooks/           # notebook điều khiển trên Kaggle, mỗi notebook một giai đoạn (mục 5.9)
  docs/                # tài liệu thiết kế
```
Không import và không sửa gì từ `src/`, `notebooks/` hay notebook dùng chung.

### 5.2 Cổng kiểm tra (bắt buộc trước khi chạy toàn bộ)
Chạy `sanity_check.py` trên Kaggle; mọi bước sau chỉ chạy khi cổng này qua:
1. Load cả hai model với `output_loading_info=True` và **assert không có missing/unexpected keys** ở head (token-classification cho base, sequence-classification cho reranker). Nếu thiếu, head bị khởi tạo ngẫu nhiên mà không báo lỗi → điểm sparse/rerank vô nghĩa.
2. Tái tạo số trên model card (sai số fp16 nhỏ):
   - Dense, query "what is the capital of China?" với 3 câu còn lại: ≈ 0.3017 / 0.7504 / 0.3203.
   - Sparse, ví dụ trong helper (query "中国的首都在哪儿"): ≈ 0.0 / 0.0 / 4.6009 / 1.5703.
   - Reranker, 3 cặp trên model card: ≈ 1.2315 / 0.5923 / 0.3041.
3. In và lưu: SHA commit của cả hai model, phiên bản `transformers`, `torch`, loại GPU.

### 5.3 Pin phiên bản
- Chọn **một** stack và không trộn: mặc định là **native `transformers>=5.18`** ở commit cụ thể của mỗi model (base hiện tại `6dde5e2…`). Nếu cổng 5.2 không qua với stack này, chuyển sang revision cũ (`9bbca17`/`8215cf0`) + `trust_remote_code=True` + phiên bản transformers tương thích, và ghi rõ lựa chọn.
- Mọi file kết quả ghi kèm SHA model + phiên bản thư viện.

### 5.4 Dữ liệu
- Tách corpus và query theo tiền tố ngôn ngữ; mỗi ngôn ngữ là một bài toán retrieval riêng (như paper đánh giá MLDR theo từng ngôn ngữ).
- Văn bản đưa vào model nguyên trạng (không thêm prefix/instruction — mGTE không dùng instruction).

### 5.5 Encode (TRM)
- Query và doc đều encode bằng cùng model, **`max_length=8192` đặt tường minh ở mọi chỗ** (helper `compute_scores` mặc định 1024, ví dụ reranker trên card dùng 512 — không dùng các default này). Không gọi `compute_scores`; gọi encode một lần cho mỗi văn bản để lấy cả dense lẫn sparse.
- fp16, attention SDPA, batch sắp theo độ dài (giảm padding), batch nhỏ cho văn bản dài.
- **Ngữ nghĩa sparse giữ đúng helper của tác giả**: trọng số = ReLU(logit) mỗi token; bỏ CLS/EOS/PAD/UNK; gộp theo **chuỗi token đã decode**, lấy **max** nếu trùng. (Gộp theo token id sẽ cho điểm khác.) Để nhanh: dựng bảng id→chuỗi một lần thay vì decode từng token, rồi biểu diễn sparse bằng ma trận scipy (cột = chuỗi token) cho mỗi ngôn ngữ.
- **Cache**: ghi ra thư mục output theo chunk (ví dụ mỗi 256 docs): dense `float16 .npy` + sparse `.npz` + danh sách docid. Khi chạy lại (với output lần trước gắn làm input), bỏ qua chunk đã có.

### 5.6 Truy hồi
- **Dense**: tích vô hướng (cosine vì đã normalize), quét toàn bộ corpus của ngôn ngữ đó (≤10k docs, không cần FAISS).
- **Sparse**: \(\sum_{t \in q \cap d} w^q_t \cdot w^d_t\), quét toàn bộ.
- **Dense+Sparse**: score = 1·dense + w·sparse. Paper (Appendix E) gộp hợp các danh sách ứng viên và cho điểm 0 nếu thiếu, nhưng không nêu k; vì corpus nhỏ, **ta tính cả hai điểm cho mọi doc** (đây là quyết định của thiết kế, cách hiểu sạch nhất của paper).
- **Chọn w**: lưới {0.001, 0.002, 0.003, 0.005, 0.007, 0.01} (khoảng paper nêu), chọn theo nDCG@10 trên **dev**, **riêng cho mỗi ngôn ngữ** (paper nêu khoảng chứ không nêu một giá trị cố định), rồi cố định khi chạy test. Ghi w đã chọn vào kết quả.
- *(Quyết định của người viết)* Kết quả chính luôn dùng w trong khoảng của paper. Nếu w tốt nhất trên dev rơi đúng biên (0.001 hoặc 0.01), chạy thêm lưới mở rộng (ví dụ 0.0003–0.03) **chỉ trên dev** và ghi vào README như một ghi chú, không thay kết quả chính.
- Mỗi query trả top-100.

### 5.6b Biến thể sparse lượng tử hóa (bổ sung 2026-12-04)
**Lý do.** Kết quả lần chạy đầu, nDCG@10 trên test fr/hi/ko:
- Dense khớp paper: 76.2 / 45.1 / 46.7.
- Sparse thấp hơn paper 0.7 / 1.3 / 2.6 điểm.
- Hybrid thấp hơn paper 5–7 điểm, thấp hơn cả Sparse.

Với lưới w của paper, điểm sparse của mình quá nhỏ để ảnh hưởng tới thứ hạng (top-1 khoảng 12–16, so với dense khoảng 0.7).

Hai bằng chứng (suy luận, vì tác giả không công bố code eval MLDR):
1. `gte_embedding.py` của tác giả có dòng bị comment `# token_weights = np.ceil(token_weights * 100)`.
2. Code eval MLDR của BGE-M3 (FlagEmbedding, `research/C_MTEB/MLDR/sparse_retrieval/step0-encode_query-and-corpus.py`), mà paper so sánh trực tiếp, lượng tử hóa trọng số query và doc thành `int(ceil(w*100))` rồi tìm kiếm bằng Lucene impact search. Điểm sparse vì thế lớn hơn khoảng 10⁴ lần.

Phép thử trên run file có sẵn (hợp top-100, w nhân 10⁴, chọn trên dev) cho Hybrid test 87.7 / 59.8 / 62.0, tức xấp xỉ Sparse + 0–0.4 điểm, đúng dạng của paper.

**Thiết kế.** Thêm hai biến thể, **giữ nguyên** bốn biến thể cũ (bản "đúng spec gốc"):
- `sparse_q`:
  - lấy vector sparse đã gộp như 5.5, đổi mỗi trọng số `w` thành `ceil(w·100)` (số nguyên ≥ 1) cho cả query và doc;
  - điểm = tích vô hướng như 5.6;
  - lượng tử hóa sau khi gộp max theo chuỗi token, tương đương làm trước vì `ceil` đơn điệu.
- `hybrid_q`:
  - `1·dense + w·sparse_q` trên mọi doc;
  - **cùng lưới w của paper** (0.001–0.01), chọn theo nDCG@10 trên **dev**, riêng từng ngôn ngữ, hòa thì lấy w nhỏ nhất;
  - lưới mở rộng ở biên vẫn chỉ chạy trên dev và chỉ ghi chú như 5.6;
  - w chọn ghi vào `w_selection_q.json`, tách riêng với `w_selection.json` để không đổi định dạng file cũ.
- Dùng lại cache encode, **không encode lại**. Chỉ chạy lại giai đoạn `search`; các biến thể cũ cho lại đúng số cũ.
- Bảng kết quả thêm hai hàng `sparse_q`, `hybrid_q`, so với số paper của Sparse và Dense+Sparse.
- *(Quyết định của người viết)* Rerank (5.7) tạm thời vẫn lấy ứng viên từ `hybrid`. Sau khi có kết quả `hybrid_q`, người dùng quyết định rerank dùng nguồn nào.

**Không làm:** không dùng Lucene/Pyserini (vẫn tính chính xác trên mọi doc), không chia điểm cho 10⁴ (phép chia đó tương đương nhân w lên 10⁴, nằm ngoài khoảng paper).

### 5.6c Biến thể sparse gộp theo token id (bổ sung 2026-12-10)
**Lý do.** Sau 5.6b, Sparse vẫn lệch paper (test `sparse_q` fr/hi/ko 87.8 / 59.7 / 61.8 so với 88.4 / 61.0 / 64.2), và lệch tăng dần fr < hi < ko. Dense khớp paper tới ±0.1, nên hidden state đã đúng; sparse head chỉ là linear + ReLU trên hidden state đó, vì vậy lệch nằm ở khâu xử lý sau.
- Đã loại (2026-12-10, chạy CPU trên cache): giả lập Pyserini `--impact --pretokenized` (bỏ key rỗng `''` sinh từ token `▁` đứng riêng). Test sparse chỉ đổi 0 / +0.04 / +0.56, dev lẫn lộn (fr −0.13, hi +0.06, ko −0.13), nên không dùng.
- Nghi vấn còn lại: code eval MLDR của BGE-M3 (`BGEM3FlagModel._process_token_weights`, mà pipeline FlagEmbedding `research/C_MTEB/MLDR/sparse_retrieval` dùng) gộp theo **`str(token_id)`**, tức `▁X` và `X` là hai term khác nhau. Mục 5.5 gộp theo chuỗi đã decode nên hai token này thành một (lấy max). Cache hiện tại không giữ token id nên phải encode lại.

**Thiết kế.**
- Encode: trong **cùng một lần** forward, ngoài vector sparse theo chuỗi decode (5.5, giữ nguyên) còn sinh thêm `sparse_id`: cùng trọng số ReLU(logit), cùng bỏ CLS/EOS/PAD/UNK và trọng số ≤ 0, nhưng key là `str(token_id)`, trùng id thì lấy max. Cache chunk ghi thêm `sparse_id_json`; chunk thiếu key này coi như chưa xong (encode lại), để không trộn cache cũ và mới.
- `sparse_id`: lượng tử hóa `ceil(w·100)` cho cả query và doc (như 5.6b và BGE-M3), điểm là tích vô hướng.
- `hybrid_id`: `1·dense + w·sparse_id` trên mọi doc, cùng lưới w của paper, chọn trên **dev** riêng từng ngôn ngữ, hòa lấy w nhỏ nhất, lưới mở rộng chỉ ghi chú. w ghi vào `w_selection_id.json`.
- Sáu biến thể cũ giữ nguyên cách tính. Vì encode lại, số của chúng được tính lại từ cache mới; dự kiến trùng số cũ (chỉ khác nhiễu fp16), nếu khác thì ghi lại.
- Rerank vẫn lấy ứng viên từ `hybrid`. Đổi nguồn ứng viên do người dùng quyết định sau.
- Bảng kết quả thêm hai hàng `sparse_id`, `hybrid_id`, so với số paper của Sparse và Dense+Sparse.

**Quy tắc chọn bản chính (chốt trước khi xem test).** Bản sparse/hybrid đưa vào báo cáo chính là cặp có **trung bình nDCG@10 dev của sparse trên 3 ngôn ngữ cao hơn** giữa `_q` và `_id`; hòa thì giữ `_q`. Số test của cả hai cặp đều báo đúng như chạy ra.

**Không làm:** không chỉnh bất kỳ tham số nào theo test; không đổi max_length hay nguồn ứng viên của reranker để kéo số về gần paper.

### 5.7 Rerank
- Đầu vào: top-100 của Dense+Sparse; cặp (query, doc), `max_length=8192`, fp16, batch theo độ dài. Điểm = logit; sắp lại 100 ứng viên.
- **Chỉ chạy trên test** (reranker không có tham số cần chỉnh trên dev). 600 query × 100 = 60k cặp ở ~8k token → ước tính vài giờ trên T4.
- **Cache theo chunk query** ra thư mục output (ví dụ mỗi 10 query một file `{qid: [(docid, score)]}`); chạy lại thì bỏ qua chunk đã xong.

### 5.7b Rerank ứng viên của `hybrid_id` (bổ sung 2026-12-10)
**Lý do.** Lần chạy 2026-12-10 cho `sparse_id` test 88.39 / 60.96 / 64.32 (paper 88.4 / 61.0 / 64.2). Theo quy tắc 5.6c (trung bình dev sparse: `_id` 73.03 > `_q` 71.73), cặp `_id` là bản chính, nên Dense+Sparse của bảng chính là `hybrid_id`. Paper rerank top-100 của Dense+Sparse, vì vậy rerank bản chính phải lấy ứng viên từ `hybrid_id`. Người dùng chọn chạy lại rerank (phương án b).

**Thiết kế.**
- CLI thêm `--rerank-source {hybrid,hybrid_id}`, mặc định `hybrid` (hành vi cũ giữ nguyên).
- `hybrid` → đọc `runs/hybrid.{lang}.test.json`, ghi variant `rerank`, cache `rerank_cache/{lang}` (như cũ).
- `hybrid_id` → đọc `runs/hybrid_id.{lang}.test.json`, ghi variant `rerank_id`, cache riêng `rerank_cache_id/{lang}` để không ghi đè cache cũ.
- Mọi tham số khác như 5.7: top-100, `max_length=8192`, fp16, chỉ test.
- Bảng kết quả thêm hàng `rerank_id`, so với số paper của + Reranker.
- Notebook `04_rerank` thêm biến `RERANK_SOURCE` (mặc định `"hybrid_id"`), `RESUME_FROM` = output `03_search` của lần encode 5.6c; vẫn mỗi phiên một ngôn ngữ.
- Gộp kết quả để nộp (hàng `rerank` cũ + các hàng mới) làm sau khi có số, không thuộc phần code này.

### 5.8 Đánh giá và đầu ra
- `evaluate.py` chứa **bản sao nguyên văn** `evaluate_document_rankings` (ghi chú rõ là bản sao từ `loadDF_and_gradeYpred.ipynb`), gọi riêng cho từng ngôn ngữ × split, chỉ với query của ngôn ngữ đó.
- **Run file** (sản phẩm chính để đối chiếu): mỗi biến thể × ngôn ngữ × split một file JSON `{query_id: [[docid, score], …]}` (top-100, đã sắp).
- **Bảng kết quả** (CSV + Markdown): hàng = biến thể, cột = fr/hi/ko × metric, kèm cột nDCG@10 của paper:

| nDCG@10 (paper, Table 18) | fr | hi | ko |
|---|---|---|---|
| Dense | 76.2 | 45.2 | 46.7 |
| Sparse | 88.4 | 61.0 | 64.2 |
| Dense+Sparse | 88.6 | 61.6 | 64.6 |
| + Reranker | 89.6 | 67.8 | 71.1 |

- Chạy Dense/Sparse/Dense+Sparse trên **cả dev và test**; Reranker chỉ test.
- Đầu ra lớn (cache embedding) nằm trong output/dataset Kaggle, không commit; commit code, README, bảng kết quả và run file của test (nhỏ, cần cho đối chiếu).

**Người dùng chốt:** tham số giữ đúng như paper; chạy test trên `clean_data`, **không** chạy thêm lượt đối chứng trên MLDR gốc. Tập dev chỉ dùng để chọn w trong khoảng paper nêu. Dùng `clean_data` nguyên trạng, kể cả các query trông bị nhiễu (ví dụ `q-fr-1`, `q-fr-34`, `q-fr-48` có "Question générée:"), vì model đối chiếu cũng chạy trên đúng dữ liệu này.

Lưu ý về số reranker của paper: Table 5 rerank ứng viên Dense và báo MLDR avg 78.7, còn Table 18 rerank ứng viên Dense+Sparse mà chỉ 73.8. Hai bảng không nhất quán, nên số reranker cao hơn Table 18 chưa chắc là lỗi.

### 5.9 Chia giai đoạn trên Kaggle
Mỗi giai đoạn là một lần "Save & Run All" riêng, dưới ~12 giờ; output của giai đoạn trước gắn làm input của giai đoạn sau:
1. **Sanity check** (5.2) — vài phút.
2. **Encode** corpus + query dev/test của 3 ngôn ngữ (5.5).
3. **Search + chọn w + chấm** Dense/Sparse/Dense+Sparse trên dev và test (5.6, 5.8) — nhẹ, có thể chạy CPU.
4. **Rerank test** (5.7) — nặng nhất; nếu quá 12 giờ thì chạy lại, cache theo chunk sẽ bỏ qua phần đã xong.

### 5.10 Nếu kết quả lệch nhiều so với paper
Kiểm tra theo thứ tự: (1) head có load đủ không (5.2); (2) độ dài cắt thực tế có phải 8192; (3) cách gộp sparse theo chuỗi token; (4) `clean_data` có khác MLDR gốc (query/doc đã bị làm sạch, ví dụ một query dev bắt đầu bằng "complex au fil du temps." trông như bị dính văn bản).

**Đã kiểm (2026-12-04):**
- Mục (4) **loại trừ**: `clean_data` fr/hi/ko giống hệt `Shitao/MLDR` @ `d67138e705d963e346253a80e59676ddb418810a`, gồm cùng docid, cùng nội dung doc (so sha1), cùng query dev/test, cùng positives/qrels.
- Lệch Hybrid được xử lý ở 5.6b.
- (2026-12-10) Bỏ key rỗng kiểu Pyserini không thu hẹp lệch Sparse; thử gộp theo token id ở 5.6c.

## 6. Để lại cho người làm
- Kích thước batch cụ thể theo độ dài, kích thước chunk cache.
- Cách đưa code và `clean_data/` lên Kaggle (ví dụ upload `clean_data/` thành một Kaggle dataset riêng tư; code qua clone repo hoặc dataset) — cấu hình được bằng đường dẫn trong `config.py`.
- Có tận dụng GPU thứ hai (chia corpus/cặp rerank cho 2 GPU) hay không.
- Kiểm tra nhanh ở local với vài chục docs trên CPU trước khi chạy trên Kaggle.
