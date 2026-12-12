# mGTE trên MLDR fr/hi/ko

## 1. Mục đích

Reproduce Table 18 (MLDR, nDCG@10) của paper mGTE (EMNLP 2024 Industry) bằng **checkpoint của tác giả, không train**, trên `clean_data` của nhóm, riêng cho fr/hi/ko. Kết quả dùng để đối chiếu với model của teammate và nộp giảng viên.

- Bốn biến thể như Table 18: Dense, Sparse, Dense+Sparse (hybrid), Dense+Sparse -> Reranker. Thêm hai biến thể lượng tử hóa `sparse_q`/`hybrid_q` (spec 5.6b) và hai biến thể gộp theo token id `sparse_id`/`hybrid_id` (spec 5.6c).
- Mọi chạy truy hồi riêng theo từng ngôn ngữ.
- Thiết kế: `docs/2026-12-03-mgte-pipeline-design.md`. Kế hoạch: `docs/plans/2026-12-03-mgte-pipeline-plan.md`, `docs/plans/2026-12-04-quantized-sparse-plan.md`.

Phiên bản pin:

- `Alibaba-NLP/gte-multilingual-base` @ `6dde5e2ebcac02a5459a3cf310346901fa1dc8ff`
- `Alibaba-NLP/gte-multilingual-reranker-base` @ `9ba3cad4568fc0c9299265c963d1eb11df23840d`
- `transformers>=5.18.0,<5.19` (xem `requirements.txt`), torch dùng bản có sẵn của Kaggle.
- `max_length=8192` truyền tường minh, fp16 + SDPA.

## 2. Đưa code và dữ liệu lên Kaggle

**Code** (chọn một):

- Upload code thành một Kaggle dataset riêng tư sao cho **gốc dataset CHỨA thư mục `mgte/`**, tức là phải có `/kaggle/input/<code-dataset>/mgte/run.py`. Zip **thư mục cha** của `mgte/` (hoặc một thư mục chỉ chứa `mgte/`), không zip bản thân `mgte/`. `CODE_DIR` = `/kaggle/input/<code-dataset>`.
- Hoặc push branch rồi `git clone -b mgte-pipeline <repo-url>` ở đầu notebook; `CODE_DIR` = đường dẫn đã clone.

`CODE_DIR` luôn là thư mục **chứa** `mgte/` (lệnh `python -m mgte.run` chạy từ đó). Cell 3 của mỗi notebook chạy `!ls {CODE_DIR}/mgte {DATA_DIR}` trước, nên đường dẫn sai hiện ra ngay.

**Dữ liệu:** upload `clean_data/` (có `corpus.jsonl`, `dev.jsonl`, `test.jsonl`, `qrels/`) thành một Kaggle dataset riêng tư; `DATA_DIR` = `/kaggle/input/<data-dataset>/clean_data`. `corpus.jsonl` là file Git LFS (746MB), cần có file thật chứ không phải con trỏ LFS.

**Cài đặt notebook trên Kaggle:**

| Notebook | Accelerator |
|---|---|
| 01_sanity, 02_encode, 04_rerank | GPU T4 (x2 cũng được, code chỉ dùng một GPU) |
| 03_search | None (CPU) cũng chạy được |

- Bật **Internet On** (cần tài khoản đã xác minh số điện thoại) để `pip` và tải model từ HuggingFace.
- Mỗi notebook dùng "Save & Run All" (chạy nền); mỗi phiên khoảng 12 giờ.
- Cell 3 gọi CLI bằng `subprocess.run(..., check=True)`: stage lỗi (sanity fail, OOM, ...) làm cell lỗi và phiên Kaggle báo **fail**, không lặng lẽ "thành công".
- Encode và rerank in một dòng cho mỗi chunk đã tính xong (thời điểm, thư mục, `chunk i/n`, số item) để ước lượng thời gian còn lại từ log Kaggle.

## 3. Thứ tự chạy và cách nối output thành input

Chạy lần lượt `notebooks/01_sanity.ipynb` -> `02_encode.ipynb` -> `03_search.ipynb` -> `04_rerank.ipynb`.

- Cell 1 của mỗi notebook đặt `CODE_DIR`, `DATA_DIR`, `WORK_DIR = "/kaggle/working/work"`, `RESUME_FROM`, `LANGS`.
- Output của notebook trước (`/kaggle/working/work`) được **gắn làm input** của notebook sau; đặt `RESUME_FROM` = `/kaggle/input/<output-notebook-truoc>/work`. `--resume-from` chép cây thư mục đó vào `WORK_DIR` và **không ghi đè** file đã có.
- 01 và 02 để `RESUME_FROM = ""` ở lần chạy đầu.

| Notebook | Stage | Việc |
|---|---|---|
| 01_sanity | `sanity` | cổng kiểm tra head và số trên model card (vài phút) |
| 02_encode | `encode` | encode corpus + query dev/test, cache theo chunk |
| 03_search | `search` | dense/sparse/hybrid, `sparse_q`/`hybrid_q` và `sparse_id`/`hybrid_id`, chọn w trên dev, chấm |
| 04_rerank | `rerank` | rerank top-100 của hybrid (`RERANK_SOURCE = "hybrid"`, variant `rerank`) hoặc của hybrid_id (`RERANK_SOURCE = "hybrid_id"`, variant `rerank_id`, mặc định trong notebook), chỉ test |

**Dừng nếu 01 fail** (`sanity.json` không có `"passed": true`). Không chạy tiếp 02.

Chạy tay từ thư mục chứa `mgte/`:

```
python -m mgte.run --stage {sanity,encode,search,rerank} --data-dir DIR --work-dir DIR [--langs fr hi ko] [--resume-from PATH] [--legacy-remote-code] [--rerank-source {hybrid,hybrid_id}]
```

**Chạy tiếp khi bị ngắt:** gắn output của phiên bị ngắt làm input và đặt `RESUME_FROM`; chunk đã xong được bỏ qua.

**02_encode quá 12 giờ:** chạy `LANGS = "fr"` trước, rồi phiên hai `LANGS = "hi ko"` với `RESUME_FROM` = output phiên đầu. `--resume-from` chỉ nhận một đường dẫn, nên phiên hai phải nối từ phiên một để output cuối có đủ 3 ngôn ngữ.

**04_rerank: nên chạy mỗi phiên một ngôn ngữ** (mặc định `LANGS = "fr"`), nối chuỗi `RESUME_FROM`:

| Phiên | `LANGS` | `RESUME_FROM` |
|---|---|---|
| 1 | `"fr"` | output của 03_search |
| 2 | `"hi"` | output của phiên 1 |
| 3 | `"ko"` | output của phiên 2 |

Output của phiên 3 có đủ 3 dòng rerank trong `results/`. Phiên nào bị ngắt thì chạy lại cùng `LANGS` với `RESUME_FROM` = output của phiên bị ngắt (`rerank_cache` được dùng lại).

## 4. Nếu sanity fail

Dừng và báo lại, không chạy tiếp. Để thử stack dự phòng:

- Thêm `--legacy-remote-code` (revision `9bbca17` cho base, `8215cf0` cho reranker, `trust_remote_code`), và dùng **work dir MỚI**, không dùng `RESUME_FROM` từ stack cũ. Không bao giờ trộn hai stack.
- Stage search từ chối chạy nếu `base_model`, `base_revision` hoặc `legacy_remote_code` trong `encode/{lang}/meta.json` khác cấu hình hiện tại. Nhưng `rerank_cache` **không kiểm tra model**, nên đổi stack mà dùng lại cache cũ sẽ lẫn điểm.
- Nếu Hub không resolve revision rút gọn (`9bbca17`/`8215cf0`), dùng SHA đầy đủ lấy từ lịch sử commit của model.

**Stack dự phòng KHÔNG chạy ngay được ("turnkey"). Dừng lại và báo trước khi dùng.** Lý do:

- Remote code năm 2024 của các revision này có thể cần transformers **4.x** và không chạy được với bản 5.18 đã pin.
- `model.py` truyền `dtype=` cho `from_pretrained`, tham số này cần transformers **≥ 4.56**. Bản 4.x cũ hơn sẽ không nhận.
- Với remote code (có unpadding), `hidden_states[-1]` có thể khác `last_hidden_state`, nên CLS dense có thể lệch.

**Cache** gắn theo id (encode) và theo query + tập ứng viên (rerank). Đổi model hoặc stack thì phải dùng work dir mới.

## 5. Layout `work_dir`

```
sanity.json
encode/{lang}/{corpus,dev,test}/chunk_*.npz
encode/{lang}/meta.json                 # môi trường phiên encode
runs/{dense,sparse,hybrid}.{lang}.{dev,test}.json
runs/{sparse_q,hybrid_q}.{lang}.{dev,test}.json
runs/{sparse_id,hybrid_id}.{lang}.{dev,test}.json
runs/rerank.{lang}.test.json
runs/rerank_id.{lang}.test.json         # rerank ứng viên hybrid_id (spec 5.7b)
rerank_cache/{lang}/chunk_*.json
rerank_cache_id/{lang}/chunk_*.json     # cache riêng của rerank_id
results/w_selection.json
results/w_selection_q.json              # w chọn trên dev cho hybrid_q
results/w_selection_id.json             # w chọn trên dev cho hybrid_id
results/rows.json
results/results.csv
results/results.md                      # nDCG@10 test so với paper + mục Meta
results/meta.json
```

- Mỗi run file là JSON `{"meta": ..., "run": {qid: [[docid, score], ...]}}` (top-100, đã sắp).
- Meta của run dense/sparse/hybrid, `*_q` và `*_id` có thêm `encode_meta`; run hybrid, hybrid_q và hybrid_id có thêm `w`.
- Mọi run file và bảng kết quả kèm meta: SHA model, version transformers/torch, GPU.

## 6. Cách chọn w và quy tắc so sánh

- Hybrid = `dense + w * sparse` trên mọi doc. w chọn trong `(0.001, 0.002, 0.003, 0.005, 0.007, 0.01)` theo nDCG@10 trên **dev**, riêng từng ngôn ngữ; hòa thì lấy w nhỏ nhất. Không chọn w theo test.
- Nếu w tốt nhất rơi đúng biên (0.001 hoặc 0.01), lưới mở rộng chỉ chạy trên dev và chỉ ghi chú, không thay kết quả chính.
- Rerank chỉ chạy trên test.
- **Biến thể lượng tử hóa `sparse_q`/`hybrid_q` (spec 5.6b):** trọng số sparse của query và doc được lượng tử hóa thành `ceil(w·100)` (như code eval MLDR của BGE-M3) trước khi tính điểm; hybrid_q = `dense + w·sparse_q`. Lưới w giữ nguyên, w chọn trên **dev** theo từng ngôn ngữ và ghi vào `results/w_selection_q.json`. Bốn biến thể cũ không đổi, rerank vẫn lấy ứng viên từ hybrid cũ. Để có hai biến thể này chỉ cần chạy lại `03_search` với `RESUME_FROM` = output của `02_encode`, không encode lại.
- **Biến thể gộp theo token id `sparse_id`/`hybrid_id` (spec 5.6c):** nghi vấn còn lại sau 5.6b là code eval MLDR của BGE-M3 gộp trọng số theo `str(token_id)` (`▁X` và `X` là hai term khác nhau), còn mục 5.5 gộp theo chuỗi đã decode (hai token này thành một, lấy max). Encode sinh thêm `sparse_id` (cùng trọng số ReLU(logit), cùng bỏ CLS/EOS/PAD/UNK và trọng số ≤ 0, key là `str(token_id)`, trùng thì lấy max) trong cùng lần forward. `sparse_id` lượng tử hóa `ceil(w·100)` cho query và doc như `sparse_q`; `hybrid_id = dense + w·sparse_id`, w chọn trên **dev** theo từng ngôn ngữ (hòa lấy w nhỏ nhất, lưới mở rộng chỉ ghi chú) và ghi vào `results/w_selection_id.json`. Sáu biến thể cũ giữ nguyên cách tính; rerank vẫn lấy ứng viên từ hybrid cũ.
  - **Quy tắc chọn bản chính (chốt trước khi xem test):** bản sparse/hybrid đưa vào báo cáo chính là cặp có **trung bình nDCG@10 dev của sparse trên 3 ngôn ngữ cao hơn** giữa `_q` và `_id`; hòa thì giữ `_q`. Số test của cả hai cặp đều báo đúng như chạy ra.
  - **Phải encode lại:** cache cũ không có `sparse_id_json`, và `load_encoded` trên cache cũ sẽ báo `RuntimeError` nêu rõ chunk thiếu `sparse_id_json`. Làm theo thứ tự: (1) chạy lại `01_sanity` vì code encoder đã đổi; (2) chạy `02_encode` vào work dir **mới** với `RESUME_FROM = ""` (không nối từ output `02_encode` cũ); (3) chạy `03_search` với `RESUME_FROM` = output của `02_encode` mới này.
  - **Đừng ghi đè `mgte/results/` ngay:** `03_search` trên cây encode mới sinh `results/rows.json`, `results.md`, `results.csv` **không có dòng rerank** (cây mới không có `rows.json` cũ và run rerank). Trước hết so số của 6 biến thể cũ ở lần chạy mới với số đã commit (spec 5.6c kỳ vọng trùng, chỉ lệch nhiễu fp16). Sau khi xem số, người chạy tự quyết cách đưa rerank trở lại bảng nộp: (a) gộp các dòng `sparse_id`/`hybrid_id` mới vào `rows.json` cũ, giữ nguyên dòng rerank cũ; hoặc (b) chạy lại `04_rerank` trên output search mới (rerank lại từ đầu, tốn vài giờ GPU).
- **Rerank ứng viên `hybrid_id` (spec 5.7b):** paper rerank top-100 của Dense+Sparse, và bản chính của Dense+Sparse là `hybrid_id`, nên `--rerank-source hybrid_id` đọc `runs/hybrid_id.{lang}.test.json`, ghi variant `rerank_id` (so với số paper của + Reranker) và dùng cache riêng `rerank_cache_id/{lang}`. Mặc định `--rerank-source hybrid` giữ nguyên hành vi cũ (`rerank`, `rerank_cache/`). Cách chạy `04_rerank` với `RERANK_SOURCE = "hybrid_id"`: phiên 1 `RESUME_FROM` = output `03_search` của lần encode 5.6c (có `hybrid_id`), mỗi phiên một ngôn ngữ như bảng ở mục 3, các phiên sau nối từ output phiên trước. Cache `rerank_cache_id` tách khỏi `rerank_cache`, nên không lẫn điểm với lần rerank cũ.
- **Chỉ so sánh theo từng ngôn ngữ** (fr/hi/ko). Không so với cột "Avg" 13 ngôn ngữ của paper.

## 7. Table 5 và Table 18 của paper không nhất quán

Table 5 rerank ứng viên Dense và báo MLDR avg 78.7, còn Table 18 rerank ứng viên Dense+Sparse mà chỉ 73.8. Hai bảng không nhất quán, nên số reranker của mình cao hơn Table 18 chưa chắc là lỗi.

## 8. Checklist khi kết quả lệch nhiều so với paper (spec 5.10)

Kiểm tra theo thứ tự:

1. Head có load đủ không (`sanity.json`, mục 5.2 của spec).
2. Độ dài cắt thực tế có phải 8192.
3. Cách gộp sparse của các biến thể chính (mục 5.5) theo **chuỗi token đã decode** (lấy max khi trùng), không theo token id. `sparse_id`/`hybrid_id` (mục 5.6c) cố ý gộp theo token id, chỉ là biến thể so sánh có kiểm soát, không thay cho cách gộp chính.
4. `clean_data` có khác MLDR gốc không (query/doc đã bị làm sạch; ví dụ một query dev bắt đầu bằng "complex au fil du temps." trông như bị dính văn bản). **Đã kiểm (spec 5.10, 2026-12-04):** `clean_data` fr/hi/ko giống hệt `Shitao/MLDR` @ `d67138e705d963e346253a80e59676ddb418810a` (cùng docid, doc, query dev/test, qrels), nên lệch so với paper không do dữ liệu.

## 9. Commit gì

- Commit: code, README, `mgte/results/` (`results.csv`, `results.md`, `rows.json`, `meta.json`, `w_selection.json`, `w_selection_q.json`, `w_selection_id.json`), run file **test** `mgte/results/runs/*.test.json` và `mgte/sanity.json` (bằng chứng cổng sanity đã qua).
- Run file dev `*.dev.json` **không** commit (nằm trong output Kaggle).
- **Không commit** cache lớn: `encode/` (`*.npz`), `rerank_cache/`, `work/`, và `results.zip` (output Kaggle, đã có trong `.gitignore`).

## 10. Kết quả

nDCG@10 trên **test**, Kaggle (Tesla T4). Số paper là Table 18. Nguồn: `results/results.md`, `results/rows.json`. **Bản chính** (chọn theo dev, spec 5.6c/5.7b) là các hàng in đậm.

| Biến thể | fr (mình) | fr (paper) | hi (mình) | hi (paper) | ko (mình) | ko (paper) |
|---|---|---|---|---|---|---|
| **Dense** | **76.2** | 76.2 | **45.1** | 45.2 | **46.7** | 46.7 |
| **Sparse (sparse_id)** | **88.4** | 88.4 | **61.0** | 61.0 | **64.3** | 64.2 |
| **Dense+Sparse (hybrid_id)** | **88.4** | 88.6 | **61.0** | 61.6 | **64.3** | 64.6 |
| **+ Reranker (rerank_id)** | **91.1** | 89.6 | **70.7** | 67.8 | **76.8** | 71.1 |
| Sparse (gộp theo chuỗi decode) | 87.7 | 88.4 | 59.7 | 61.0 | 61.6 | 64.2 |
| Dense+Sparse (thang float) | 83.5 | 88.6 | 54.3 | 61.6 | 57.7 | 64.6 |
| + Reranker (ứng viên thang float) | 90.2 | 89.6 | 69.3 | 67.8 | 74.8 | 71.1 |
| Sparse_q | 87.8 | 88.4 | 59.7 | 61.0 | 61.8 | 64.2 |
| Hybrid_q | 87.8 | 88.6 | 59.5 | 61.6 | 62.0 | 64.6 |

- **Bản chính** (spec 5.6c, 5.7b): sparse gộp theo `str(token_id)` như code eval MLDR của BGE-M3, lượng tử hóa `ceil(w·100)`; hybrid_id = `dense + w·sparse_id`, w chọn trên dev; rerank top-100 của hybrid_id, `max_length=8192`. Cặp `_id` được chọn theo quy tắc chốt trước: trung bình nDCG@10 dev của sparse trên 3 ngôn ngữ `_id` 73.03 > `_q` 71.73.
- Lệch so với paper: Dense và Sparse |Δ| ≤ 0.12; Dense+Sparse −0.21 / −0.65 / −0.28 (fr / hi / ko); + Reranker **cao hơn** paper +1.5 / +2.9 / +5.7. Recall@100 của hybrid_id trên test: 97.5 / 89.0 / 86.5.
- Vì sao chọn gộp theo token id: Dense khớp paper nên hidden state đúng; lệch Sparse nằm ở bước gộp. Gộp theo chuỗi decode (`gte_embedding.py`, mục 5.5) nhập `▁X` với `X`; gộp theo id giữ chúng riêng. Bỏ key rỗng kiểu Pyserini đã thử và loại (spec 5.6c).
- Hybrid ≈ Sparse: ở thang lượng tử hóa, w = 0.001 (biên dưới) và lưới dev gần như phẳng, dense chủ yếu chỉ phá hòa; paper có Hybrid cao hơn Sparse 0.2–0.6.
- Reranker cao hơn Table 18 và không có tham số hợp lệ nào để kéo xuống (paper ghi 8192, không chỉnh theo test). Ứng viên tốt hơn (hybrid_id so với hybrid thang float) cho rerank cao hơn nữa. Paper cũng không nhất quán: Table 5 báo reranker MLDR avg 78.7, Table 18 chỉ 73.8 (mục 7).
- Các hàng không in đậm giữ lại để đối chứng: Dense+Sparse thang float lệch nặng vì lưới w của paper chỉ hợp với sparse lượng tử hóa (spec 5.6b); `_q` lượng tử hóa nhưng vẫn gộp theo chuỗi decode.
- Encode lại cho 5.6c tái lập đúng số cũ của dense/sparse/hybrid/sparse_q/hybrid_q (lệch 0.000 trên cả dev và test). Hàng + Reranker (ứng viên thang float) là từ lần chạy 2026-12-05.

w đã chọn trên dev (`results/w_selection.json`, `w_selection_q.json`, `w_selection_id.json`):

| | fr | hi | ko |
|---|---|---|---|
| w (hybrid) | 0.01 | 0.01 | 0.01 |
| w (hybrid_q) | 0.001 | 0.001 | 0.001 |
| w (hybrid_id) | 0.001 | 0.001 | 0.001 |

Ghi chú lưới mở rộng (chỉ chạy trên dev, không thay kết quả chính). Mọi lựa chọn đều rơi biên:

- **hybrid** (biên 0.01), nDCG@10 dev tại w = 0.01 / 0.02 / 0.03: fr 82.8 / 85.2 / 86.7; hi 55.6 / 59.0 / 60.3; ko 61.2 / 66.0 / 67.4. Điểm còn tăng ngoài lưới, nghĩa là lưới của paper không hợp với sparse thang float.
- **hybrid_q** (biên 0.001), nDCG@10 dev tại w = 0.0003 / 0.0005 / 0.001: fr 88.7 / 88.7 / 88.7; hi 59.1 / 59.1 / 59.3; ko 67.3 / 67.2 / 67.2.
- **hybrid_id** (biên 0.001), nDCG@10 dev tại w = 0.0003 / 0.0005 / 0.001: fr 89.05 / 89.05 / 88.91; hi 60.43 / 60.39 / 60.33; ko 70.10 / 70.10 / 70.07. Chênh ≤ 0.14, lưới gần như phẳng.

Meta lần chạy (từ `results/meta.json` và meta của run file):

- `Alibaba-NLP/gte-multilingual-base` @ `6dde5e2ebcac02a5459a3cf310346901fa1dc8ff`, `Alibaba-NLP/gte-multilingual-reranker-base` @ `9ba3cad4568fc0c9299265c963d1eb11df23840d`, native (không `trust_remote_code`).
- transformers 5.18.0, torch 2.11.0+cu130, GPU Tesla T4 (encode và rerank). Stage search chạy trên CPU, không ảnh hưởng điểm.
- Lần chạy theo spec 5.6c/5.7b: sanity 2026-12-10 04:33 UTC, encode 2026-12-10 (fr/hi/ko xong lúc 05:38 / 05:51 / 06:18 UTC), rerank_id xong 2026-12-10 16:01 UTC, mỗi ngôn ngữ khoảng 2 giờ 10 phút.

## 11. MuPLeR

Chạy cùng pipeline trên MuPLeR (`eherra/MuPLeR-retrieval`, 14 ngôn ngữ, chỉ có split test, không có `dev.jsonl`). Spec: `mgte/docs/2026-12-12-mgte-mupler-design.md`.

1. **Tải snapshot** (lệnh tải do người dùng tự chạy):

   ```
   huggingface-cli download eherra/MuPLeR-retrieval --repo-type dataset --revision 5b011e904f56d91e6ee8855000f4496bacf0d0b5 --local-dir <SRC>
   ```

2. **Chuyển sang layout `clean_data`** (không có `dev.jsonl`):

   ```
   python -I mgte/mupler.py --src <SRC> --out <OUT>
   ```

3. **Upload `<OUT>` lên Kaggle** làm dataset dữ liệu (`DATA_DIR` trỏ vào đó).
4. **Chạy 01 -> 04** với `NO_DEV = True` ở 02_encode, 03_search, 04_rerank (01_sanity không đọc dữ liệu), `LANGS` đủ 14 ngôn ngữ (`el en es fi fr it lt lv nl pl pt sk sl sv`) và `RERANK_SOURCE = "hybrid_id"`. Dùng work dir **mới**, không `--resume-from` từ output MLDR. Passage MuPLeR chỉ khoảng 200 token nên 14 ngôn ngữ có thể chạy trong một phiên; cách chia mỗi phiên một ngôn ngữ ở mục 3 vẫn dùng được nếu cần. Chạy tay: `python -m mgte.run --stage {encode,search,rerank} --no-dev ...`.
   - `--no-dev` phải khớp với data: data có `dev.jsonl` mà bật cờ, hoặc không có `dev.jsonl` mà thiếu cờ, đều báo `ValueError` nhắc `--no-dev`.
   - `encode` chỉ encode corpus và test. `search` chỉ xử lý test và chỉ sinh `dense`, `sparse_id`, `hybrid_id`. `rerank` vẫn chỉ chạy trên test, ứng viên từ `hybrid_id` (variant `rerank_id`); `--rerank-source hybrid` sẽ báo thiếu run vì chế độ này không sinh `hybrid`.
5. **w cố định 0.001** cho `hybrid_id`, không chọn lại. MuPLeR không có dev, mà chọn w theo test là không được; nên dùng w đã chọn trên dev của MLDR (fr, hi, ko đều ra 0.001, `mgte/results/w_selection_id.json`, hằng `MLDR_HYBRID_ID_W` trong `config.py`, có test giữ hai nơi khớp nhau). `results/w_selection_id.json` của lần chạy MuPLeR ghi `{"w": 0.001, "fixed": true, "source": ...}` cho từng ngôn ngữ, và meta của run `hybrid_id` có `"w": 0.001`.
6. **Bảng kết quả không có cột paper** (paper mGTE không có MuPLeR; không so với Table 18). Biến thể không có dữ liệu (`sparse`, `hybrid`, `sparse_q`, `hybrid_q`, `rerank`) hiện "—".
7. **Chép kết quả về `mgte/results_mupler/`**, cùng cấu trúc với `mgte/results/` (kèm meta: SHA model, version transformers/torch, GPU). Chép thêm `DATA_DIR/source.json` (repo dataset + revision + số lượng, do `mgte/mupler.py` ghi) vào `mgte/results_mupler/`, vì meta của run (`env_meta`) không ghi revision của dataset.
