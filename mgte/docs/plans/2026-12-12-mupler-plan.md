# mGTE trên MuPLeR: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chạy pipeline mGTE hiện có trên MuPLeR-retrieval (14 ngôn ngữ, chỉ có test) mà không tối ưu tham số nào. Biến thể báo cáo: `dense`, `sparse_id`, `hybrid_id` (w cố định 0.001 lấy từ MLDR), `rerank_id`.

**Architecture:**
- Script tự chứa `mgte/mupler.py` chuyển parquet của MuPLeR sang layout `clean_data`, không có dev.
- Cờ `--no-dev` (`Config.no_dev`) cho encode/search/rerank chỉ làm việc với test. Search chỉ sinh 3 biến thể và dùng `MLDR_HYBRID_ID_W` thay cho `select_w`.
- `write_results` nhận `compare_paper` để bảng MuPLeR không có cột paper.

**Tech Stack:** Python, numpy, scipy, pytest; pandas + pyarrow (local đã có pandas 3.0.6, pyarrow 26) chỉ cho phần đọc parquet của `mupler.py`.

**Spec:** `mgte/docs/2026-12-12-mgte-mupler-design.md` (pipeline gốc: `mgte/docs/2026-12-03-mgte-pipeline-design.md`).

## Global Constraints

- Chỉ sửa và tạo file trong `mgte/`. Không đụng `src/`, `notebooks/` ở gốc, `configs/`, `clean_data/`, `loadDF_and_gradeYpred.ipynb`.
- `evaluate_document_rankings` giữ nguyên văn.
- **Không có `--no-dev` thì hành vi MLDR không đổi:** mọi test hiện có trong `mgte/tests` phải pass mà **không sửa** test nào.
- Dataset: `eherra/MuPLeR-retrieval` @ `5b011e904f56d91e6ee8855000f4496bacf0d0b5`. 14 ngôn ngữ, theo thứ tự `("el", "en", "es", "fi", "fr", "it", "lt", "lv", "nl", "pl", "pt", "sk", "sl", "sv")`. Mỗi ngôn ngữ có 10.000 doc và 200 query.
- Định dạng id: doc `doc-{lang}-{id}`, query `q-{lang}-{uuid}`. File qrels là `qrels/qrels.mldr-v1.0-{lang}-test.tsv`, mỗi dòng `qid\tQ0\tdocid\tscore`.
- `MLDR_HYBRID_ID_W = 0.001` (trong `mgte/config.py`). Phải bằng `w` của fr/hi/ko trong `mgte/results/w_selection_id.json`.
- `mgte/mupler.py` chỉ import stdlib và pandas (import pandas trong hàm). **Không import `mgte.*`**, vì script chạy bằng `python -I mgte/mupler.py` và `-I` bao gồm `-P`.
- File ghi ra dùng UTF-8, `ensure_ascii=False`, xuống dòng `\n` (mở với `newline="\n"`, vì Windows).
- Lệnh test: `python -m pytest mgte/tests -v`. Không tải dataset hay model, không chạy GPU. Các lệnh đó đưa cho người dùng tự chạy.

## Review Focus

1. **Quên `--no-dev` hoặc dùng nhầm data dir.**
   - Data không có `dev.jsonl` mà thiếu `--no-dev`: encode/search/rerank phải dừng với `ValueError` có chữ `--no-dev`.
   - Có `--no-dev` mà data có `dev.jsonl` (MLDR): cũng dừng.
   - Test ở Task 3.
2. **Cột paper lọt vào MuPLeR fr.** Với `no_dev`, `results.md` không được chứa "paper" ở bất kỳ ô nào. Test ở Task 2 và Task 3.
3. **Query không có qrels hoặc qrels trỏ tới id không tồn tại.** Hàm chấm sẽ raise khi run có query không nằm trong qrels, nên converter phải bắt lỗi này sớm: tập query của test phải bằng tập query của qrels, và mọi docid trong qrels phải có trong corpus. Test ở Task 1.
4. **Id trùng hoặc `title` không rỗng.** Trùng doc/query id thì raise. Có `title` khác rỗng cũng raise, vì spec giả định title rỗng; nếu sai thì phải hỏi lại cách ghép. Test ở Task 1.
5. **Ghi đè data dir cũ.** `--out` đã có `corpus.jsonl` thì `FileExistsError`, không ghi đè. Test ở Task 1.

---

### Task 1: Converter `mgte/mupler.py`

**Files:**
- Create: `mgte/mupler.py`
- Test: `mgte/tests/test_mupler.py`

**Interfaces:**
- Produces:
  - Hằng số `REPO = "eherra/MuPLeR-retrieval"`, `REVISION = "5b011e904f56d91e6ee8855000f4496bacf0d0b5"`, `LANGS` (14 ngôn ngữ như Global Constraints).
  - `convert_lang(lang: str, corpus: list[dict], queries: list[dict], qrels: list[dict]) -> tuple[list[dict], list[dict], list[str]]`. Input là các row parquet: corpus `{"id","text","title"}`, queries `{"id","text"}`, qrels `{"query-id","corpus-id","score"}`. Trả về `(corpus_rows, test_rows, qrels_lines)`:
    - `corpus_rows`: `{"docid","text"}`;
    - `test_rows`: `{"query_id","query"}`;
    - `qrels_lines`: `"q-{lang}-…\tQ0\tdoc-{lang}-…\t{score}"`.
    - Giữ thứ tự row. Lỗi dữ liệu raise `ValueError` (Review Focus 3, 4).
  - `read_rows(src: Path, config: str) -> list[dict]`: đọc `src/{config}/test-*.parquet` bằng pandas.
  - `write_data_dir(out: Path, converted: dict[str, tuple[list[dict], list[dict], list[str]]], source: dict) -> None`:
    - ghi `corpus.jsonl` và `test.jsonl` (gộp các ngôn ngữ theo thứ tự key), `qrels/qrels.mldr-v1.0-{lang}-test.tsv`, `source.json`;
    - **không** ghi `dev.jsonl`;
    - `out/corpus.jsonl` đã tồn tại thì `FileExistsError`.
  - `main(argv: list[str] | None = None, expected: tuple[int, int] = (10000, 200)) -> None`:
    - CLI `--src PATH --out PATH [--langs ...]` (mặc định `LANGS`);
    - số doc hoặc số query của một ngôn ngữ khác `expected` thì `ValueError`;
    - `source.json` = `{"repo": REPO, "revision": REVISION, "langs": {lang: {"docs": n, "queries": n, "qrels": n}}}`.

- [ ] **Step 1: Viết test fail.** Tất cả nằm trong `mgte/tests/test_mupler.py` và dùng fixture row nhỏ: 2 ngôn ngữ (fr, el), mỗi ngôn ngữ 3 doc và 2 query, mỗi query 1 qrel.
  - `test_convert_lang_ids_and_qrels`: kiểm tra `corpus_rows[0] == {"docid": "doc-fr-1", "text": …}`, `test_rows[0]["query_id"] == "q-fr-<uuid>"`, `qrels_lines[0] == "q-fr-<uuid>\tQ0\tdoc-fr-<cid>\t1"`.
  - `test_convert_lang_rejects_bad_data` (parametrize), mỗi trường hợp raise `ValueError`: qrels trỏ doc không có; qrels trỏ query không có; có query không có qrels; doc id trùng; query id trùng; title khác rỗng.
  - `test_write_data_dir_loads_with_pipeline`:
    - sau `write_data_dir`, `mgte.data.load_corpus(out, ["fr","el"])` và `load_queries(out, "test", …)` trả đúng số doc/query cho từng ngôn ngữ;
    - `not (out / "dev.jsonl").exists()`;
    - một run hoàn hảo (mỗi query xếp doc đúng đầu tiên) qua `mgte.evaluate.evaluate_run(run, "fr", "test", out / "qrels")` cho `nDCG@10 == 100.0`;
    - `source.json` có `revision == REVISION`.
  - `test_write_data_dir_refuses_overwrite`: gọi lần hai thì `FileExistsError`.
  - `test_main_end_to_end_parquet`:
    - `pytest.importorskip("pyarrow")`;
    - ghi fixture thành parquet `src/{lang}-{corpus,queries,qrels}/test-00000-of-00001.parquet` bằng pandas;
    - `main([...], expected=(3, 2))` tạo đủ file;
    - `main` với `expected=(10000, 200)` raise `ValueError`.
  - `test_mupler_is_self_contained`: mã nguồn `mupler.py` không chứa `"import mgte"` và `"from mgte"`.

- [ ] **Step 2: Chạy, xác nhận fail.** Run: `python -m pytest mgte/tests/test_mupler.py -v`. Expected: FAIL (`ModuleNotFoundError: mgte.mupler`).

- [ ] **Step 3: Viết `mgte/mupler.py`** theo Interfaces. Có `if __name__ == "__main__": main()`.

- [ ] **Step 4: Chạy, xác nhận pass.**
  - Run: `python -m pytest mgte/tests -v`. Expected: toàn bộ PASS.
  - Chạy thêm `python -I mgte/mupler.py --help`. Expected: in usage, exit 0.

- [ ] **Step 5: Commit**
```bash
git add mgte/mupler.py mgte/tests/test_mupler.py
git commit -m "feat(mgte): convert MuPLeR parquet to clean_data layout without dev"
```

### Task 2: `write_results` cho ngôn ngữ ngoài fr/hi/ko và không cột paper

**Files:**
- Modify: `mgte/evaluate.py` (`write_results`)
- Test: `mgte/tests/test_evaluate.py`

**Interfaces:**
- Produces: `write_results(rows: list[dict], out_dir: Path, meta: dict, compare_paper: bool = True) -> None`.
  - Thứ tự cột ngôn ngữ: fr/hi/ko (nếu có) trước, sau đó các ngôn ngữ khác có trong row test, xếp theo alphabet.
  - Ô có "(paper …)" chỉ khi `compare_paper` là True **và** `PAPER_NDCG10[variant]` có `lang`. Ngược lại ô là `f"{v:.1f}"`.
  - `results.csv` và `meta.json` không đổi.

- [ ] **Step 1: Viết test fail** trong `mgte/tests/test_evaluate.py`.
  - `test_write_results_no_paper_mode`: các row test `dense` 80.0 fr và `hybrid_id` 70.0 el, gọi `compare_paper=False`, `meta={}`. Kỳ vọng:
    - dòng header là `"| variant | fr | el |"`;
    - có `"| dense | 80.0 | — |"` và `"| hybrid_id | — | 70.0 |"`;
    - `"paper" not in md`.
  - `test_write_results_extra_langs_order`: row `dense` cho sv, en, fr, ko với `compare_paper=True`. Kỳ vọng header `"| variant | fr | ko | en | sv |"`, ô fr và ko có "(paper", ô en và sv không có.

- [ ] **Step 2: Chạy, xác nhận fail.** Run: `python -m pytest mgte/tests/test_evaluate.py -v`. Expected: FAIL (`TypeError` với `compare_paper` / thiếu cột el).

- [ ] **Step 3: Sửa `write_results`** theo Interfaces.

- [ ] **Step 4: Chạy, xác nhận pass.** Run: `python -m pytest mgte/tests -v`. Expected: toàn bộ PASS, kể cả các test `write_results` cũ không sửa.

- [ ] **Step 5: Commit**
```bash
git add mgte/evaluate.py mgte/tests/test_evaluate.py
git commit -m "feat(mgte): results table supports extra langs and no paper column"
```

### Task 3: Cờ `--no-dev` (encode/search/rerank), notebook, README

**Files:**
- Modify: `mgte/config.py`, `mgte/run.py`, `mgte/notebooks/02_encode.ipynb`, `mgte/notebooks/03_search.ipynb`, `mgte/notebooks/04_rerank.ipynb`, `mgte/README.md`
- Test: `mgte/tests/test_run.py`

**Interfaces:**
- Consumes: `write_results(..., compare_paper)` (Task 2). Layout data của Task 1 (không có `dev.jsonl`).
- Produces:
  - `Config.no_dev: bool = False` và hằng `MLDR_HYBRID_ID_W = 0.001` trong `mgte/config.py`. CLI `--no-dev` (`store_true`) tạo `Config(no_dev=True)`.
  - **Kiểm tra chế độ** `_check_dev_mode(cfg)`, gọi đầu `stage_encode`, `stage_search`, `stage_rerank`:
    - `not cfg.no_dev` và thiếu `data_dir/dev.jsonl` → `ValueError` có chữ "--no-dev";
    - `cfg.no_dev` và có `dev.jsonl` → `ValueError` có chữ "--no-dev".
  - **Khi `no_dev`:**
    - encode chỉ encode `corpus` và `test`;
    - search chỉ xử lý test và chỉ ghi `runs/{dense,sparse_id,hybrid_id}.{lang}.test.json`. `sparse_id` tính như nhánh MLDR (`quantize` cả q lẫn d). `hybrid_id = hybrid_scores(dense, sparse_id, MLDR_HYBRID_ID_W)`. Meta của run `hybrid_id` có `"w": 0.001`;
    - không gọi `select_w`, chỉ ghi `results/w_selection_id.json` với mỗi lang `{"w": 0.001, "fixed": true, "source": "MLDR dev (mgte/results/w_selection_id.json)"}`, không có `w_selection.json`/`w_selection_q.json`;
    - `_save_rows` truyền `compare_paper=not cfg.no_dev`.
  - Rerank không đổi logic. Chạy với `--rerank-source hybrid_id`.

- [ ] **Step 1: Viết test fail** trong `mgte/tests/test_run.py`. Dùng helper `_no_dev_data(tiny_data)` xóa `dev.jsonl` và `qrels/*-dev.tsv` của fixture `tiny_data`, cùng `_cfg` có thêm `no_dev=True`.
  - `test_no_dev_end_to_end`: chạy encode → search → `stage_rerank(..., source="hybrid_id")`. Kỳ vọng:
    - tên run file đúng bằng `{dense,sparse_id,hybrid_id}.{fr,hi}.test.json` cộng `rerank_id.{fr,hi}.test.json` (8 file);
    - không có thư mục `encode/*/dev`;
    - `w_selection_id.json["fr"] == {"w": 0.001, "fixed": True, "source": …}`, không có `w_selection.json`;
    - mọi row có `split == "test"`;
    - `"paper" not in results.md`.
  - `test_no_dev_hybrid_id_uses_fixed_w`: mọi doc có mặt trong cả ba top-k thỏa `score == dense + 0.001 * sparse_id` (theo mẫu `test_stage_search_hybrid_id_is_dense_plus_w_sparse_id`).
  - `test_dev_mode_mismatch_raises`:
    - data không dev + `no_dev=False` → `stage_encode` và `stage_search` raise `ValueError` khớp `"--no-dev"`;
    - `stage_rerank` cũng raise như vậy (gọi trực tiếp, chưa cần run);
    - data có dev (`tiny_data` gốc) + `no_dev=True` → `stage_encode` raise `ValueError` khớp `"--no-dev"`.
  - `test_mldr_hybrid_id_w_matches_results`: `MLDR_HYBRID_ID_W == json(mgte/results/w_selection_id.json)[lang]["w"]` cho fr, hi, ko. Lấy đường dẫn từ `Path(mgte.__file__).parent`.
  - `test_main_no_dev_flag`: monkeypatch `mgte.run.stage_encode`. `main([... "--stage", "encode", "--no-dev"])` cho `cfg.no_dev is True`, thiếu cờ thì `False`.

- [ ] **Step 2: Chạy, xác nhận fail.** Run: `python -m pytest mgte/tests/test_run.py -v`. Expected: FAIL (`Config` không có `no_dev`, `ImportError MLDR_HYBRID_ID_W`).

- [ ] **Step 3: Sửa `config.py` và `run.py`** theo Interfaces. Nhánh MLDR của `stage_search` giữ nguyên tính toán và thứ tự ghi. Nhánh `no_dev` có thể là một hàm riêng.

- [ ] **Step 4: Chạy, xác nhận pass.** Run: `python -m pytest mgte/tests -v`. Expected: toàn bộ PASS, không sửa test cũ nào.

- [ ] **Step 5: Notebook và README.**
  - **Notebook 02/03/04:** cell 0 thêm `NO_DEV = False` với comment `# True cho MuPLeR (data không có dev.jsonl)`. Cell gọi CLI thêm `*(["--no-dev"] if NO_DEV else [])`. Sửa notebook qua `json`, giữ cấu trúc file.
  - **README: thêm mục "11. MuPLeR"** gồm:
    - tải snapshot: `huggingface-cli download eherra/MuPLeR-retrieval --repo-type dataset --revision 5b011e904f56d91e6ee8855000f4496bacf0d0b5 --local-dir <SRC>`;
    - chuyển dữ liệu: `python -I mgte/mupler.py --src <SRC> --out <OUT>`;
    - upload `<OUT>` lên Kaggle;
    - chạy 01→04 với `NO_DEV = True`, `LANGS` đủ 14 ngôn ngữ, `RERANK_SOURCE = "hybrid_id"`, work dir mới (không resume từ MLDR);
    - w cố định 0.001 lấy từ MLDR và lý do;
    - bảng không có cột paper; kết quả chép về `mgte/results_mupler/`.

- [ ] **Step 6: Chạy lại toàn bộ test.** Run: `python -m pytest mgte/tests -v`. Expected: toàn bộ PASS.

- [ ] **Step 7: Commit**
```bash
git add mgte/config.py mgte/run.py mgte/tests/test_run.py mgte/notebooks/02_encode.ipynb mgte/notebooks/03_search.ipynb mgte/notebooks/04_rerank.ipynb mgte/README.md
git commit -m "feat(mgte): --no-dev mode with fixed MLDR hybrid_id w for MuPLeR"
```
