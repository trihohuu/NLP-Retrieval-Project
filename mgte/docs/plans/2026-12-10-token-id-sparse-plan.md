# Biến thể sparse gộp theo token id — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm 2 biến thể `sparse_id`/`hybrid_id`: sparse gộp theo `str(token_id)` (như BGE-M3) rồi lượng tử hóa `ceil(w·100)`. Giữ nguyên 6 biến thể cũ.

**Architecture:**
- Encoder sinh thêm `sparse_id` trong cùng lần forward, bằng chính `token_weights_to_dict` với bảng key `[str(i) for i in range(V)]`.
- Cache chunk ghi thêm `sparse_id_json`; chunk thiếu key này coi như chưa xong.
- `stage_search` tính thêm `sparse_id`/`hybrid_id` giống hệt cách làm `sparse_q`/`hybrid_q`, w ghi vào `w_selection_id.json`.

**Tech Stack:** Python 3.12, numpy, scipy, pytest (local, không torch).

**Spec:** `mgte/docs/2026-12-03-mgte-pipeline-design.md`, mục **5.6c** (và 5.5, 5.6b). Plan trước: `mgte/docs/plans/2026-12-04-quantized-sparse-plan.md`.

## Global Constraints

- Chỉ sửa file trong `mgte/`. Không sửa `src/`, `notebooks/`, `configs/`, `loadDF_and_gradeYpred.ipynb`, `clean_data/`.
- Không đổi cách tính, tên file, định dạng của 6 biến thể cũ (`dense`, `sparse`, `hybrid`, `sparse_q`, `hybrid_q`, `rerank`), kể cả `w_selection.json`, `w_selection_q.json`.
- `sparse_id`: cùng trọng số ReLU(logit), bỏ CLS/EOS/PAD/UNK và trọng số ≤ 0, key = `str(token_id)`, trùng thì lấy max; sau đó `quantize` (có sẵn) cho cả query và doc.
- `hybrid_id = 1·dense + w·sparse_id`, lưới `cfg.w_grid`, chọn bằng `select_w` (cứng trên dev), hòa lấy w nhỏ nhất. **Không bao giờ chọn w theo test.**
- `max_length=8192` vẫn truyền tường minh (không đổi `batching.py`).
- Rerank không đổi: vẫn đọc `runs/hybrid.{lang}.test.json`.
- Lệnh test: `python -m pytest mgte/tests -v`.
- Sau mỗi task: DỪNG, báo cáo (file/commit, input→output thực tế, kết quả test, ý kiến reviewer) và đợi lệnh.

## Review Focus

1. **Cache cũ (không có `sparse_id_json`) phải bị encode lại, không được load lặng lẽ.** Test: `test_chunk_without_sparse_id_is_reencoded` (Task 1).
2. **Không lẫn `sparse_id` với `sparse`.** Encoder giả cho `sparse_id` trọng số khác (2.0 so với 1.0) nên điểm `sparse_id` phải đúng bằng 4 × điểm `sparse_q`. Test: `test_stage_search_sparse_id_uses_id_vectors` (Task 2).
3. **Key id vẫn bỏ special token và trọng số ≤ 0, lấy max khi trùng id.** Test: `test_token_weights_by_id_keys` (Task 1).
4. **`w_selection.json`/`w_selection_q.json` giữ nguyên;** w của `hybrid_id` chỉ nằm trong `w_selection_id.json`. Test: trong `test_end_to_end_tiny` (Task 2).
5. **Rerank vẫn lấy ứng viên từ `hybrid`;** tên `hybrid_id.*` không đụng đường dẫn `hybrid.*`. Test: `test_end_to_end_tiny` đếm đúng 30 run file (Task 2).

---

### Task 1: Encoder và cache mang thêm `sparse_id`

**Files:**
- Modify: `mgte/sparse.py`, `mgte/model.py` (`TRMEncoder`), `mgte/encode.py`, `mgte/sanity_check.py` (chỉ unpack), `mgte/run.py` (chỉ `_load_split` và chỗ gọi)
- Test: `mgte/tests/test_sparse.py`, `mgte/tests/test_encode.py`, `mgte/tests/test_run.py` (encoder giả)

**Interfaces:**
- Produces:
  - `build_id_keys(n: int) -> list[str]` trong `mgte/sparse.py`, trả `[str(i) for i in range(n)]`.
  - `Encoder.encode(texts) -> tuple[np.ndarray, list[SparseVec], list[SparseVec]]` = (dense, sparse theo chuỗi decode, sparse theo id).
  - `load_encoded(out_dir) -> tuple[list[str], np.ndarray, list[SparseVec], list[SparseVec]]` = (ids, dense, sparse, sparse_id).
  - `_load_split(cfg, lang, name, expected_ids) -> tuple[np.ndarray, list[SparseVec], list[SparseVec]]`.

- [ ] **Step 1: Viết test fail**

`mgte/tests/test_sparse.py`:
```python
def test_token_weights_by_id_keys():
    out = token_weights_to_dict(
        weights=[9, 0.5, 0.0, 0.8, 0.3, 9],
        input_ids=[0, 1, 2, 3, 1, 4],
        id_to_str=build_id_keys(5),
        skip_ids={0, 4},
    )
    # id 1 xuất hiện 2 lần -> max 0.5; id 3 tách riêng dù decode có thể trùng chuỗi; id 2 trọng số 0 bị bỏ
    assert out == {"1": 0.5, "3": 0.8}
```
`mgte/tests/test_encode.py`: `CountingEncoder.encode` trả thêm `[{f"#{t}": 2.0} for t in texts]`; mọi chỗ unpack `load_encoded` đổi sang 4 phần tử; chunk tạo tay ở `test_resume_ignores_tmp_and_mismatched_chunks` thêm `sparse_id_json`. Trong `test_encode_roundtrip` thêm:
```python
    out_ids, dense, sparse, sparse_id = load_encoded(tmp_path)
    assert sparse_id == [{f"#{t}": 2.0} for t in texts]
```
Test mới:
```python
def test_chunk_without_sparse_id_is_reencoded(tmp_path):
    ids, texts = _data(2)
    with open(tmp_path / "chunk_00000.npz", "wb") as f:  # chunk kiểu cũ (trước spec 5.6c)
        np.savez_compressed(f, ids=np.array(ids, dtype=str),
                            dense=np.zeros((2, DIM), dtype=np.float16), sparse_json=np.array("[{}, {}]"))
    enc = CountingEncoder()
    encode_collection(ids, texts, enc, tmp_path, chunk_size=2)
    assert enc.n_texts == 2
    assert load_encoded(tmp_path)[3] == [{f"#{t}": 2.0} for t in texts]
```
`mgte/tests/test_run.py`: `BagOfWordsEncoder.encode` trả thêm `sparse_id = [{f"id:{w}": 2.0 for w in text.split()} ...]`.

- [ ] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest mgte/tests -v`
Expected: FAIL (`ImportError: build_id_keys`, unpack sai số phần tử, chunk cũ không bị encode lại)

- [ ] **Step 3: Sửa code**

- `sparse.py`: thêm `build_id_keys`.
- `model.py`: `TRMEncoder.__init__` thêm `self.id_keys = build_id_keys(len(self.tokenizer))`; `encode` gọi `token_weights_to_dict` lần thứ hai với `self.id_keys` trên cùng `w[j, :len(ids[i])]`, trả `(dense, sparse, sparse_id)`.
- `encode.py`: Protocol trả 3 phần; `_write_chunk(path, ids, dense, sparse, sparse_id)` ghi thêm `sparse_id_json`; `_chunk_done` trả False nếu `"sparse_id_json" not in z.files`; `load_encoded` trả 4 phần.
- `sanity_check.py`: unpack 3 phần, bỏ qua `sparse_id` (không đổi các check).
- `run.py`: `_load_split` trả `(dense, sparse, sparse_id)`; `stage_search` tạm bỏ qua `sparse_id` (`_`) cho tới Task 2.

- [ ] **Step 4: Chạy lại toàn bộ test**

Run: `python -m pytest mgte/tests -v`
Expected: tất cả PASS

- [ ] **Step 5: Commit**

```bash
git add mgte/sparse.py mgte/model.py mgte/encode.py mgte/sanity_check.py mgte/run.py mgte/tests/test_sparse.py mgte/tests/test_encode.py mgte/tests/test_run.py
git commit -m "feat(mgte): encode token-id keyed sparse vectors alongside decoded ones (spec 5.6c)"
```

---

### Task 2: `sparse_id`/`hybrid_id` trong `search`, bảng kết quả, README

**Files:**
- Modify: `mgte/run.py` (`stage_search`), `mgte/config.py` (`PAPER_NDCG10`), `mgte/evaluate.py` (`_VARIANTS`), `mgte/README.md` (mục 1, 3, 5, 6, 10)
- Test: `mgte/tests/test_run.py`, `mgte/tests/test_evaluate.py`

**Interfaces:**
- Consumes: `_load_split` 3 phần (Task 1); có sẵn `quantize`, `sparse_scores`, `select_w`, `hybrid_scores`, `top_k`, `_record`.
- Produces: run file `runs/{sparse_id,hybrid_id}.{lang}.{dev,test}.json`; `results/w_selection_id.json` (cùng cấu trúc `{lang: select_w(...)}`); row `variant` ∈ `{"sparse_id", "hybrid_id"}`; meta `hybrid_id` có `"w"`, mọi run có `"encode_meta"`.

- [ ] **Step 1: Viết test fail**

`test_end_to_end_tiny`: danh sách variant thêm `"sparse_id", "hybrid_id"`; `len(names) == 30`, `len(rows) == 30`; thêm:
```python
    w_sel_id = json.loads((results / "w_selection_id.json").read_text(encoding="utf-8"))
    assert set(w_sel_id) == {"fr", "hi"}
    assert set(w_sel_id["fr"]) == {"w", "grid", "at_edge", "extended"}
    hid = json.loads((runs / "hybrid_id.fr.test.json").read_text(encoding="utf-8"))["meta"]
    assert hid["w"] == w_sel_id["fr"]["w"]
```
Test mới:
```python
def test_stage_search_sparse_id_uses_id_vectors(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())  # sparse 1.0 -> 100 ; sparse_id 2.0 -> 200
    stage_search(cfg)
    runs = cfg.work_dir / "runs"
    sq = json.loads((runs / "sparse_q.fr.test.json").read_text(encoding="utf-8"))["run"]
    sid = json.loads((runs / "sparse_id.fr.test.json").read_text(encoding="utf-8"))["run"]
    for qid in sq:
        assert [d for d, _ in sid[qid]] == [d for d, _ in sq[qid]]
        for (_, a), (_, b) in zip(sq[qid], sid[qid]):
            assert b == pytest.approx(a * 4)
```
`mgte/tests/test_evaluate.py`:
```python
def test_write_results_id_rows(tmp_path):
    rows = [{"variant": v, "split": "test", "lang": "fr", "nDCG@10": 88.0,
             "Recall@10": 0.0, "Recall@100": 0.0, "MRR@10": 0.0} for v in ("sparse_id", "hybrid_id")]
    write_results(rows, tmp_path, {})
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| sparse_id | 88.0 (paper 88.4, -0.4) |" in md
    assert "| hybrid_id | 88.0 (paper 88.6, -0.6) |" in md
```

- [ ] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest mgte/tests/test_run.py mgte/tests/test_evaluate.py -v`
Expected: FAIL (thiếu run file `*_id`, thiếu `w_selection_id.json`, thiếu hàng trong `results.md`)

- [ ] **Step 3: Sửa code**

- `config.py`: `PAPER_NDCG10` thêm `"sparse_id"` (= số `"sparse"`) và `"hybrid_id"` (= số `"hybrid"`).
- `evaluate.py`: `_VARIANTS = ("dense", "sparse", "hybrid", "sparse_q", "hybrid_q", "sparse_id", "hybrid_id", "rerank")`.
- `run.py` `stage_search`: làm y như `sparse_q`: `quantize` doc `sparse_id` một lần mỗi lang; mỗi split `sparse_scores(quantize(q_sparse_id), d_sparse_id_q)`; `select_w` trên dev; thêm 2 variant vào `scores`, meta `hybrid_id` có `"w"`; ghi `w_selection_id.json` qua `_write_json`.

- [ ] **Step 4: Chạy lại toàn bộ test**

Run: `python -m pytest mgte/tests -v`
Expected: tất cả PASS

- [ ] **Step 5: README**

- Mục 1, 3, 5: thêm `sparse_id`/`hybrid_id`, `runs/{sparse_id,hybrid_id}.…`, `results/w_selection_id.json`.
- Mục 6: đoạn ngắn về 5.6c (gộp theo `str(token_id)` như BGE-M3, lượng tử hóa, chọn w trên dev, quy tắc chọn bản chính theo dev đã chốt). Ghi rõ: **phải chạy lại `02_encode` vào work dir MỚI, `RESUME_FROM = ""`** (cache cũ thiếu `sparse_id_json` sẽ bị encode lại), rồi `03_search`.
- Mục 10: thêm chỗ trống cho hai hàng mới.

- [ ] **Step 6: Commit**

```bash
git add mgte/run.py mgte/config.py mgte/evaluate.py mgte/README.md mgte/tests/test_run.py mgte/tests/test_evaluate.py
git commit -m "feat(mgte): sparse_id/hybrid_id variants in search stage (spec 5.6c)"
```

- [ ] **Step 7: Đưa lệnh chạy cho người dùng (không tự chạy)**

Notebook không cần sửa. Người dùng cập nhật code dataset trên Kaggle, chạy `01_sanity` (code encoder đã đổi), `02_encode` vào work dir mới (`fr` rồi `hi ko` nếu sợ quá 12 giờ), rồi `03_search` với `RESUME_FROM` = output `02_encode`.
