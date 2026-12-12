# Biến thể sparse lượng tử hóa — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm 2 biến thể `sparse_q` và `hybrid_q` (trọng số sparse = `ceil(w·100)`) vào giai đoạn `search`, giữ nguyên 4 biến thể cũ. Mục đích là kiểm tra xem lệch Hybrid so với paper có phải do thang điểm sparse không.

**Architecture:**
- Một hàm thuần `quantize` trong `mgte/sparse.py`.
- `stage_search` trong `mgte/run.py` tính thêm ma trận điểm `sparse_q` từ cache encode cũ. Không encode lại.
- `hybrid_q` chọn w bằng `select_w` có sẵn (cứng trên dev) với cùng lưới w của paper. Kết quả chọn w ghi vào file riêng `w_selection_q.json`.
- Bảng kết quả thêm hai hàng.

**Tech Stack:** Python 3.12, numpy, scipy, pytest (local, không torch).

**Spec:** `mgte/docs/2026-12-03-mgte-pipeline-design.md`, mục **5.6b** (và 5.6, 5.8). Plan gốc: `mgte/docs/plans/2026-12-03-mgte-pipeline-plan.md`.

## Global Constraints

- Chỉ sửa file trong `mgte/`. Không sửa `src/`, `notebooks/`, `configs/`, `loadDF_and_gradeYpred.ipynb`, `clean_data/`.
- Không đổi hành vi, tên file hay định dạng của 4 biến thể cũ (`dense`, `sparse`, `hybrid`, `rerank`), kể cả `w_selection.json`.
- Lượng tử hóa: mỗi trọng số `w > 0` trong vector sparse đã gộp (dict chuỗi token → trọng số) thành `float(math.ceil(w * 100))`, áp cho **cả query lẫn doc**.
- `hybrid_q = 1·dense + w·sparse_q` trên mọi doc. Lưới `cfg.w_grid` = `(0.001, 0.002, 0.003, 0.005, 0.007, 0.01)`. Chọn theo nDCG@10 trên **dev**, riêng từng ngôn ngữ; hòa thì lấy w nhỏ nhất. Lưới mở rộng `cfg.w_grid_extended` chỉ chạy trên dev khi ở biên, chỉ ghi chú. **Không bao giờ chọn w theo test.**
- Rerank không đổi: vẫn đọc `runs/hybrid.{lang}.test.json`.
- Lệnh test: `python -m pytest mgte/tests -v`.
- Sau mỗi task: DỪNG, báo cáo (file/commit, input→output thực tế, kết quả test, ý kiến reviewer) và đợi lệnh.

## Review Focus

1. **`quantize` không được sửa vector đầu vào.** Vector float còn dùng cho `sparse`/`hybrid` cùng lần chạy. Test: `test_quantize_does_not_mutate_input` (Task 1).
2. **Trọng số dương rất nhỏ phải thành 1, không thành 0.** Ví dụ 1e-6 → 1.0. `ceil` đảm bảo điều này; dùng `round` hoặc `int` sẽ sai. Test: `test_quantize_ceil_values` (Task 1).
3. **`w_selection.json` giữ đúng định dạng cũ;** w của `hybrid_q` chỉ nằm trong `w_selection_q.json`. Test: trong `test_end_to_end_tiny` (Task 2).
4. **Rerank vẫn lấy ứng viên từ `hybrid`, không phải `hybrid_q`.** Tên file `hybrid_q.*` không được trùng với glob hay đường dẫn `hybrid.*`. Test: `test_end_to_end_tiny` kiểm tra đúng 22 run file, và `rerank.*` vẫn được sinh (Task 2).
5. **Bảng `results.md` hiển thị `sparse_q`/`hybrid_q` so với số paper của Sparse/Dense+Sparse,** không `KeyError` khi tra `PAPER_NDCG10`. Test: `test_write_results_quantized_rows` (Task 2).

---

### Task 1: Hàm `quantize`

**Files:**
- Modify: `mgte/sparse.py`
- Test: `mgte/tests/test_sparse.py`

**Interfaces:**
- Produces: `quantize(vecs: list[SparseVec]) -> list[SparseVec]` trả list dict mới, cùng key, giá trị `float(math.ceil(w * 100))`.

- [ ] **Step 1: Viết test fail** (thêm vào `mgte/tests/test_sparse.py`)

```python
def test_quantize_ceil_values():
    out = quantize([{"a": 0.5, "b": 0.0123, "c": 1e-6, "d": 2.0}, {}])
    assert out == [{"a": 50.0, "b": 2.0, "c": 1.0, "d": 200.0}, {}]


def test_quantize_does_not_mutate_input():
    vecs = [{"a": 0.5}]
    quantize(vecs)
    assert vecs == [{"a": 0.5}]


def test_quantize_then_scores_are_integer_dot():
    q = quantize([{"a": 0.011, "b": 0.5}])               # a->2, b->50
    d = quantize([{"a": 0.02}, {"b": 0.031, "x": 1.0}])  # a->2 ; b->4
    np.testing.assert_allclose(sparse_scores(q, d), [[4.0, 200.0]])
```

- [ ] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest mgte/tests/test_sparse.py -v`
Expected: `ImportError: cannot import name 'quantize'`

- [ ] **Step 3: Viết `quantize` trong `mgte/sparse.py`** (dùng `math.ceil`; docstring ghi nguồn: dòng comment trong `gte_embedding.py` và FlagEmbedding MLDR `int(np.ceil(value * 100))`, spec 5.6b)

- [ ] **Step 4: Chạy lại toàn bộ test**

Run: `python -m pytest mgte/tests -v`
Expected: tất cả PASS

- [ ] **Step 5: Commit**

```bash
git add mgte/sparse.py mgte/tests/test_sparse.py
git commit -m "feat(mgte): quantize sparse weights as ceil(w*100) (spec 5.6b)"
```

---

### Task 2: `sparse_q`/`hybrid_q` trong giai đoạn `search`, bảng kết quả, README

**Files:**
- Modify: `mgte/run.py` (`stage_search`)
- Modify: `mgte/config.py` (`PAPER_NDCG10`)
- Modify: `mgte/evaluate.py` (`_VARIANTS`)
- Modify: `mgte/README.md` (mục 3, 5, 6, 10)
- Test: `mgte/tests/test_run.py`, `mgte/tests/test_evaluate.py`

**Interfaces:**
- Consumes: `quantize` (Task 1); có sẵn `sparse_scores`, `select_w`, `hybrid_scores`, `top_k`, `_record`.
- Produces:
  - run file `runs/{sparse_q,hybrid_q}.{lang}.{dev,test}.json`;
  - `results/w_selection_q.json` (cùng cấu trúc `{lang: select_w(...)}` như `w_selection.json`);
  - row `variant` ∈ `{"sparse_q", "hybrid_q"}` trong `rows.json`/`results.csv`;
  - meta run `hybrid_q` có `"w"`, mọi run `*_q` có `"encode_meta"` như run cũ.

- [ ] **Step 1: Viết test fail**

Trong `mgte/tests/test_run.py`, sửa `test_end_to_end_tiny`:
```python
    expected = [
        f"{v}.{lang}.{split}.json"
        for v in ("dense", "sparse", "hybrid", "sparse_q", "hybrid_q")
        for lang in ("fr", "hi")
        for split in ("dev", "test")
    ] + [f"rerank.{lang}.test.json" for lang in ("fr", "hi")]
    assert names == sorted(expected)
    assert len(names) == 22
    ...
    assert len(rows) == 22
    w_sel = json.loads((results / "w_selection.json").read_text(encoding="utf-8"))
    w_sel_q = json.loads((results / "w_selection_q.json").read_text(encoding="utf-8"))
    assert set(w_sel) == set(w_sel_q) == {"fr", "hi"}
    assert set(w_sel_q["fr"]) == {"w", "grid", "at_edge", "extended"}
    assert w_sel_q["fr"]["w"] in cfg.w_grid
    hq = json.loads((runs / "hybrid_q.fr.test.json").read_text(encoding="utf-8"))["meta"]
    assert hq["w"] == w_sel_q["fr"]["w"]
```
Thêm test mới:
```python
def test_stage_search_sparse_q_scores_are_quantized(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())  # sparse = {từ: 1.0} -> lượng tử hóa thành 100.0
    stage_search(cfg)
    runs = cfg.work_dir / "runs"
    s = json.loads((runs / "sparse.fr.test.json").read_text(encoding="utf-8"))["run"]
    sq = json.loads((runs / "sparse_q.fr.test.json").read_text(encoding="utf-8"))["run"]
    for qid in s:
        assert [d for d, _ in sq[qid]] == [d for d, _ in s[qid]]
        for (_, a), (_, b) in zip(s[qid], sq[qid]):
            assert b == pytest.approx(a * 10_000)
```
Trong `mgte/tests/test_evaluate.py`:
```python
def test_write_results_quantized_rows(tmp_path):
    rows = [
        {"variant": v, "split": "test", "lang": "fr",
         "nDCG@10": 88.0, "Recall@10": 0.0, "Recall@100": 0.0, "MRR@10": 0.0}
        for v in ("sparse", "sparse_q", "hybrid_q")
    ]
    write_results(rows, tmp_path, {})
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| sparse_q | 88.0 (paper 88.4, -0.4) |" in md
    assert "| hybrid_q | 88.0 (paper 88.6, -0.6) |" in md
    names = [line.split("|")[1].strip() for line in md.splitlines()[2:7]]
    assert names == ["dense", "sparse", "hybrid", "sparse_q", "hybrid_q"]
```

- [ ] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest mgte/tests/test_run.py mgte/tests/test_evaluate.py -v`
Expected: FAIL (thiếu run file `*_q`, thiếu `w_selection_q.json`, thiếu hàng `sparse_q` trong `results.md`)

- [ ] **Step 3: Sửa code**

- `mgte/config.py`: thêm `"sparse_q"` (cùng số với `"sparse"`) và `"hybrid_q"` (cùng số với `"hybrid"`) vào `PAPER_NDCG10`.
- `mgte/evaluate.py`: `_VARIANTS = ("dense", "sparse", "hybrid", "sparse_q", "hybrid_q", "rerank")`.
- `mgte/run.py` `stage_search`:
  - lượng tử hóa `d_sparse` **một lần** cho mỗi ngôn ngữ;
  - với mỗi split, tính `sparse_q[split] = sparse_scores(quantize(q_sparse), d_sparse_q)`;
  - gọi `select_w(dense["dev"], sparse_q["dev"], …)` với cùng tham số như `hybrid`;
  - thêm `"sparse_q"` và `"hybrid_q"` vào dict `scores`. Meta `hybrid_q` có `"w": w_q`;
  - ghi `w_selection_q.json` theo cùng cách ghi `w_selection.json` (atomic qua `_write_json`).

- [ ] **Step 4: Chạy lại toàn bộ test**

Run: `python -m pytest mgte/tests -v`
Expected: tất cả PASS

- [ ] **Step 5: README** (`mgte/README.md`)

- Mục 3: hàng `03_search` ghi thêm `sparse_q`/`hybrid_q`.
- Mục 5: thêm layout `runs/{sparse_q,hybrid_q}.…` và `results/w_selection_q.json`.
- Mục 6: thêm một đoạn ngắn: lý do (spec 5.6b), công thức `ceil(w·100)`, cùng lưới w, chọn trên dev, chỉ cần chạy lại `03_search` với `RESUME_FROM` = output `02_encode`, không encode lại.
- Mục 10: thêm chỗ trống cho hai hàng mới.

- [ ] **Step 6: Commit**

```bash
git add mgte/run.py mgte/config.py mgte/evaluate.py mgte/README.md mgte/tests/test_run.py mgte/tests/test_evaluate.py
git commit -m "feat(mgte): sparse_q/hybrid_q variants in search stage (spec 5.6b)"
```

- [ ] **Step 7: Đưa lệnh chạy cho người dùng (không tự chạy)**

Notebook `03_search.ipynb` không cần sửa. Người dùng cập nhật code dataset trên Kaggle rồi chạy lại `03_search` với `RESUME_FROM` trỏ tới output `02_encode`.
