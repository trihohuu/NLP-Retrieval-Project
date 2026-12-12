# Rerank ứng viên hybrid_id — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cho stage `rerank` chọn nguồn ứng viên `hybrid` (mặc định, như cũ) hoặc `hybrid_id` (ghi variant `rerank_id`).

**Architecture:** `stage_rerank(cfg, reranker=None, source="hybrid")` tra một bảng nhỏ `source -> (variant, thư mục cache)`; `main` thêm cờ `--rerank-source`. `rerank.py` không đổi.

**Tech Stack:** Python 3.12, numpy, pytest (local, không torch).

**Spec:** `mgte/docs/2026-12-03-mgte-pipeline-design.md`, mục **5.7b** (và 5.7, 5.6c).

## Global Constraints

- Chỉ sửa file trong `mgte/`. Không sửa `src/`, `notebooks/` ở gốc repo, `configs/`, `clean_data/`, `loadDF_and_gradeYpred.ipynb`.
- Mặc định `--rerank-source hybrid`: hành vi, tên file (`rerank.{lang}.test.json`), cache (`rerank_cache/{lang}`) không đổi.
- `hybrid_id`: đọc `runs/hybrid_id.{lang}.test.json`, ghi `runs/rerank_id.{lang}.test.json`, row `variant="rerank_id"`, cache `rerank_cache_id/{lang}`.
- Rerank chỉ trên test, top-`cfg.top_k` (100), `max_length=8192` (không đổi `model.py`/`batching.py`).
- `PAPER_NDCG10["rerank_id"]` = số của `"rerank"` (89.6 / 67.8 / 71.1); `_VARIANTS` thêm `"rerank_id"` sau `"rerank"`.
- Lệnh test: `python -m pytest mgte/tests -v`.

## Review Focus

1. **Mặc định giữ hành vi cũ.** `test_end_to_end_tiny` (không truyền source) vẫn ra đúng 30 run file với `rerank.*`, không có `rerank_id.*`.
2. **Ứng viên lấy đúng nguồn.** Với `hybrid_id`, tập doc của mỗi query trong `rerank_id` phải bằng top-k của `hybrid_id` (không phải `hybrid`). Test: `test_stage_rerank_hybrid_id_source`.
3. **Cache tách riêng.** Chạy `hybrid_id` không được ghi vào `rerank_cache/`. Test: cùng test trên.
4. **Thiếu run nguồn thì báo rõ** (`FileNotFoundError` nêu tên file `hybrid_id.*`).
5. **Giá trị source lạ bị từ chối** (argparse `choices`; `stage_rerank` raise `ValueError`).

---

### Task 1: `--rerank-source` và variant `rerank_id`

**Files:**
- Modify: `mgte/run.py` (`stage_rerank`, `main`), `mgte/config.py`, `mgte/evaluate.py`, `mgte/notebooks/04_rerank.ipynb`, `mgte/README.md` (mục 3, 5, 6)
- Test: `mgte/tests/test_run.py`, `mgte/tests/test_evaluate.py`

**Interfaces:**
- Produces: `stage_rerank(cfg: Config, reranker=None, source: str = "hybrid") -> None`; CLI `--rerank-source {hybrid,hybrid_id}` (default `hybrid`) truyền vào `stage_rerank` khi `--stage rerank`.

- [ ] **Step 1: Viết test fail**

`mgte/tests/test_run.py`:
```python
def test_stage_rerank_hybrid_id_source(tiny_data, tmp_path):
    cfg = _cfg(tiny_data, tmp_path)
    stage_encode(cfg, encoder=BagOfWordsEncoder())
    stage_search(cfg)
    stage_rerank(cfg, reranker=LookupReranker(), source="hybrid_id")
    runs = cfg.work_dir / "runs"
    assert not list(runs.glob("rerank.*"))
    assert not (cfg.work_dir / "rerank_cache").exists()
    assert (cfg.work_dir / "rerank_cache_id" / "fr").is_dir()
    for lang in ("fr", "hi"):
        hid = json.loads((runs / f"hybrid_id.{lang}.test.json").read_text(encoding="utf-8"))["run"]
        rid = json.loads((runs / f"rerank_id.{lang}.test.json").read_text(encoding="utf-8"))["run"]
        assert set(rid) == set(hid)
        for q in hid:
            assert {d for d, _ in rid[q]} == {d for d, _ in hid[q][: cfg.top_k]}
    rows = json.loads((cfg.work_dir / "results" / "rows.json").read_text(encoding="utf-8"))
    assert {r["lang"] for r in rows if r["variant"] == "rerank_id"} == {"fr", "hi"}


def test_stage_rerank_rejects_unknown_source(tiny_data, tmp_path):
    with pytest.raises(ValueError):
        stage_rerank(_cfg(tiny_data, tmp_path), reranker=LookupReranker(), source="sparse")


def test_stage_rerank_missing_hybrid_id_run(tiny_data, tmp_path):
    with pytest.raises(FileNotFoundError, match="hybrid_id"):
        stage_rerank(_cfg(tiny_data, tmp_path), reranker=LookupReranker(), source="hybrid_id")
```
Thêm test CLI: `main([... "--stage", "rerank", "--rerank-source", "hybrid_id", ...])` gọi `stage_rerank` với `source="hybrid_id"` (monkeypatch `mgte.run.stage_rerank`, theo cách `test_main_resume_from_copies` đang làm), và `--rerank-source bogus` làm argparse `SystemExit`.
`mgte/tests/test_evaluate.py`: hàng `rerank_id` 90.0 fr → `"| rerank_id | 90.0 (paper 89.6, +0.4) |"` có trong `results.md`.

- [ ] **Step 2: Chạy, xác nhận fail**

Run: `python -m pytest mgte/tests/test_run.py mgte/tests/test_evaluate.py -v`
Expected: FAIL (`stage_rerank` không nhận `source`, thiếu hàng `rerank_id`)

- [ ] **Step 3: Sửa code** theo Global Constraints. `main` chỉ truyền `source` khi stage là `rerank`. Notebook `04_rerank.ipynb`: cell 1 thêm `RERANK_SOURCE = "hybrid_id"` kèm comment (`"hybrid"` = biến thể rerank cũ), cell gọi CLI thêm `"--rerank-source", RERANK_SOURCE`; giữ nguyên cấu trúc JSON notebook, sửa bằng `json` để không làm hỏng file.

- [ ] **Step 4: Chạy toàn bộ test**

Run: `python -m pytest mgte/tests -v`
Expected: tất cả PASS

- [ ] **Step 5: README** mục 3 (hàng 04_rerank + `RERANK_SOURCE`), mục 5 (`runs/rerank_id.*`, `rerank_cache_id/`), mục 6 (đoạn ngắn 5.7b: `RESUME_FROM` phiên 1 = output `03_search` của lần encode 5.6c, mỗi phiên một ngôn ngữ, cache riêng).

- [ ] **Step 6: Commit**

```bash
git add mgte/run.py mgte/config.py mgte/evaluate.py mgte/notebooks/04_rerank.ipynb mgte/README.md mgte/tests/test_run.py mgte/tests/test_evaluate.py
git commit -m "feat(mgte): rerank hybrid_id candidates as rerank_id (spec 5.7b)"
```
