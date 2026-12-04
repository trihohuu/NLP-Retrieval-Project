# mGTE trên MLDR fr/hi/ko

## 1. Mục đích

Reproduce Table 18 (MLDR, nDCG@10) của paper mGTE (EMNLP 2024 Industry) bằng **checkpoint của tác giả, không train**, trên `clean_data` của nhóm, riêng cho fr/hi/ko. Kết quả dùng để đối chiếu với model của teammate và nộp giảng viên.

- Bốn biến thể như Table 18: Dense, Sparse, Dense+Sparse (hybrid), Dense+Sparse -> Reranker.
- Mọi chạy truy hồi riêng theo từng ngôn ngữ.
- Thiết kế: `docs/2026-12-03-mgte-pipeline-design.md`. Kế hoạch: `docs/plans/2026-12-03-mgte-pipeline-plan.md`.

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
| 03_search | `search` | dense/sparse/hybrid và `sparse_q`/`hybrid_q`, chọn w trên dev, chấm |
| 04_rerank | `rerank` | rerank top-100 của hybrid, chỉ test |

**Dừng nếu 01 fail** (`sanity.json` không có `"passed": true`). Không chạy tiếp 02.

Chạy tay từ thư mục chứa `mgte/`:

```
python -m mgte.run --stage {sanity,encode,search,rerank} --data-dir DIR --work-dir DIR [--langs fr hi ko] [--resume-from PATH] [--legacy-remote-code]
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
runs/rerank.{lang}.test.json
rerank_cache/{lang}/chunk_*.json
results/w_selection.json
results/w_selection_q.json              # w chọn trên dev cho hybrid_q
results/rows.json
results/results.csv
results/results.md                      # nDCG@10 test so với paper + mục Meta
results/meta.json
```

- Mỗi run file là JSON `{"meta": ..., "run": {qid: [[docid, score], ...]}}` (top-100, đã sắp).
- Meta của run dense/sparse/hybrid và `*_q` có thêm `encode_meta`; run hybrid và hybrid_q có thêm `w`.
- Mọi run file và bảng kết quả kèm meta: SHA model, version transformers/torch, GPU.

## 6. Cách chọn w và quy tắc so sánh

- Hybrid = `dense + w * sparse` trên mọi doc. w chọn trong `(0.001, 0.002, 0.003, 0.005, 0.007, 0.01)` theo nDCG@10 trên **dev**, riêng từng ngôn ngữ; hòa thì lấy w nhỏ nhất. Không chọn w theo test.
- Nếu w tốt nhất rơi đúng biên (0.001 hoặc 0.01), lưới mở rộng chỉ chạy trên dev và chỉ ghi chú, không thay kết quả chính.
- Rerank chỉ chạy trên test.
- **Biến thể lượng tử hóa `sparse_q`/`hybrid_q` (spec 5.6b):** trọng số sparse của query và doc được lượng tử hóa thành `ceil(w·100)` (như code eval MLDR của BGE-M3) trước khi tính điểm; hybrid_q = `dense + w·sparse_q`. Lưới w giữ nguyên, w chọn trên **dev** theo từng ngôn ngữ và ghi vào `results/w_selection_q.json`. Bốn biến thể cũ không đổi, rerank vẫn lấy ứng viên từ hybrid cũ. Để có hai biến thể này chỉ cần chạy lại `03_search` với `RESUME_FROM` = output của `02_encode`, không encode lại.
- **Chỉ so sánh theo từng ngôn ngữ** (fr/hi/ko). Không so với cột "Avg" 13 ngôn ngữ của paper.

## 7. Table 5 và Table 18 của paper không nhất quán

Table 5 rerank ứng viên Dense và báo MLDR avg 78.7, còn Table 18 rerank ứng viên Dense+Sparse mà chỉ 73.8. Hai bảng không nhất quán, nên số reranker của mình cao hơn Table 18 chưa chắc là lỗi.

## 8. Checklist khi kết quả lệch nhiều so với paper (spec 5.10)

Kiểm tra theo thứ tự:

1. Head có load đủ không (`sanity.json`, mục 5.2 của spec).
2. Độ dài cắt thực tế có phải 8192.
3. Cách gộp sparse theo **chuỗi token đã decode** (lấy max khi trùng), không theo token id.
4. `clean_data` có khác MLDR gốc không (query/doc đã bị làm sạch; ví dụ một query dev bắt đầu bằng "complex au fil du temps." trông như bị dính văn bản).

## 9. Commit gì

- Commit: code, README, `results/` (`results.csv`, `results.md`, `w_selection.json`, `rows.json`) và run file **test** (`mgte/results/runs/`).
- **Không commit** cache lớn: `encode/` (`*.npz`), `rerank_cache/`, `work/` (đã có trong `.gitignore`).

## 10. Kết quả (điền sau khi chạy)

nDCG@10 trên **test**. Số paper là Table 18.

| Biến thể | fr (mình) | fr (paper) | hi (mình) | hi (paper) | ko (mình) | ko (paper) |
|---|---|---|---|---|---|---|
| Dense | | 76.2 | | 45.2 | | 46.7 |
| Sparse | | 88.4 | | 61.0 | | 64.2 |
| Dense+Sparse | | 88.6 | | 61.6 | | 64.6 |
| + Reranker | | 89.6 | | 67.8 | | 71.1 |
| Sparse_q | | 88.4 | | 61.0 | | 64.2 |
| Hybrid_q | | 88.6 | | 61.6 | | 64.6 |

w đã chọn trên dev (từ `results/w_selection.json`, và `results/w_selection_q.json` cho hybrid_q):

| | fr | hi | ko |
|---|---|---|---|
| w (hybrid) | | | |
| w (hybrid_q) | | | |

Ghi chú lưới mở rộng (nếu w rơi biên): _chưa có_

Meta lần chạy (SHA model, transformers, torch, GPU): _điền từ `results/meta.json`_
