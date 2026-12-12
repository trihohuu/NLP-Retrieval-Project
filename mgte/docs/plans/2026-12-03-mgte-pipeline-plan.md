# mGTE Retrieval Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tái tạo bảng MLDR (Table 18) của paper mGTE cho fr/hi/ko trên `clean_data` bằng checkpoint của tác giả. Gồm 4 biến thể: Dense, Sparse, Dense+Sparse, +Reranker. Đầu ra là run file và bảng metric để đối chiếu với model của teammate.

**Architecture:** Package Python `mgte/` ở gốc repo, mỗi module một trách nhiệm:
- dữ liệu;
- biểu diễn sparse;
- tìm kiếm và fusion;
- chấm điểm;
- encode có cache;
- rerank có cache;
- wrapper model;
- CLI theo giai đoạn.

Phần logic thuần (numpy/scipy) test ở local bằng encoder/reranker giả. Phần phụ thuộc torch/model được kiểm bằng giai đoạn `sanity` chạy trên Kaggle. Mỗi giai đoạn Kaggle gọi `python -m mgte.run --stage …`.

**Tech Stack:** Python 3.12, numpy, scipy (sparse), pytest; trên Kaggle thêm torch (có sẵn), `transformers>=5.18.0,<5.19`, `huggingface_hub`.

**Spec:** `mgte/docs/2026-12-03-mgte-pipeline-design.md` (người thực hiện đọc cả spec lẫn plan).

## Global Constraints

- Toàn bộ code nằm trong `mgte/`. Không import, không sửa `src/`, `notebooks/`, `configs/`, `loadDF_and_gradeYpred.ipynb`, `clean_data/`.
- Model: `Alibaba-NLP/gte-multilingual-base` @ `6dde5e2ebcac02a5459a3cf310346901fa1dc8ff` và `Alibaba-NLP/gte-multilingual-reranker-base` @ `9ba3cad4568fc0c9299265c963d1eb11df23840d`. Stack mặc định là native transformers (không `trust_remote_code`). Stack fallback: revision `9bbca17` / `8215cf0` + `trust_remote_code=True`. Không trộn hai stack.
- `max_length=8192` truyền **tường minh** vào mọi lần gọi tokenizer (query, doc, cặp rerank).
- fp16, `attn_implementation="sdpa"`.
- Dense = vector CLS của hidden state cuối, L2-normalize, đủ 768 chiều.
- Sparse giữ đúng ngữ nghĩa của helper `gte_embedding.py`: trọng số = ReLU(logit); bỏ token id CLS/EOS/PAD/UNK; bỏ trọng số ≤ 0; gộp theo **chuỗi token đã decode** và lấy max khi trùng.
- Hybrid = `1·dense + w·sparse`, tính trên mọi doc. Lưới w = `(0.001, 0.002, 0.003, 0.005, 0.007, 0.01)`, chọn theo nDCG@10 trên dev, riêng từng ngôn ngữ; hòa thì lấy w nhỏ nhất. Nếu w tốt nhất nằm ở biên thì chạy thêm lưới mở rộng `(0.0003, 0.0005, 0.02, 0.03)` **chỉ trên dev** và chỉ ghi chú, không thay kết quả chính.
- Mỗi query trả top-100. Reranker chấm lại top-100 của Hybrid, **chỉ trên test**.
- Truy hồi tách riêng theo ngôn ngữ (lấy từ tiền tố id: `doc-fr-…`, `q-ko-…`).
- Mọi run file và bảng kết quả kèm `meta`: SHA model, phiên bản transformers/torch, GPU.
- Ghi cache ra đĩa theo kiểu nguyên tử: ghi file `.tmp` rồi `os.replace`.

## Review Focus

1. **Văn bản bị cắt ngắn hơn 8192 token một cách im lặng.** Người dùng kỳ vọng mọi tokenizer call đều nhận `max_length=8192, truncation=True`. Test: `test_tokenize_texts_passes_max_length` và `test_tokenize_pairs_passes_max_length` (Task 5).
2. **Kaggle ngắt giữa lúc ghi chunk, hoặc config đổi giữa hai lần chạy.** Chunk dở (`.tmp`) phải bị bỏ qua; chunk có id không khớp phải được encode lại, không dùng nhầm. Test: `test_resume_ignores_tmp_and_mismatched_chunks` (Task 4).
3. **Query hoặc doc có vector sparse rỗng** (mọi token bị bỏ hoặc có trọng số 0). Điểm sparse phải bằng 0 và không crash. Test: `test_sparse_scores_empty_vectors` (Task 2).
4. **Điểm hòa nhau trong ranking.** Thứ tự phải ổn định theo thứ tự doc trong corpus và không có docid trùng; nếu trùng, hàm chấm sẽ raise. Test: `test_top_k_ties_stable_and_unique` (Task 3).
5. **Rò rỉ giữa các ngôn ngữ.** Query fr không được chấm trên doc hi, và hàm chấm chỉ nhận query của đúng ngôn ngữ đó. Test: `test_stage_search_keeps_languages_separate` (Task 7).

---

### Task 1: Scaffold, config, nạp dữ liệu

**Files:**
- Create: `mgte/__init__.py` (rỗng), `mgte/config.py`, `mgte/data.py`, `mgte/requirements.txt`, `mgte/requirements-dev.txt`, `mgte/tests/__init__.py`, `mgte/tests/conftest.py`
- Test: `mgte/tests/test_data.py`

**Interfaces:**
- Produces:
  - `Config`: frozen dataclass. Các trường như sau (default lấy từ Global Constraints):
    - `data_dir: Path`, `work_dir: Path`
    - `languages: tuple[str, ...] = ("fr","hi","ko")`
    - `base_model`, `base_revision`, `reranker_model`, `reranker_revision`
    - `legacy_remote_code: bool = False`
    - `max_length: int = 8192`, `top_k: int = 100`
    - `w_grid`, `w_grid_extended`
    - `encode_chunk_size: int = 256`, `rerank_chunk_queries: int = 10`, `max_batch_tokens: int = 16384`
    - property `qrels_dir -> Path` (= `data_dir/"qrels"`)
  - Hằng số module:
    - `LEGACY_BASE_REVISION = "9bbca17"`, `LEGACY_RERANKER_REVISION = "8215cf0"`
    - `PAPER_NDCG10: dict[str, dict[str, float]]` = `{"dense": {"fr": 76.2, "hi": 45.2, "ko": 46.7}, "sparse": {"fr": 88.4, "hi": 61.0, "ko": 64.2}, "hybrid": {"fr": 88.6, "hi": 61.6, "ko": 64.6}, "rerank": {"fr": 89.6, "hi": 67.8, "ko": 71.1}}`
  - `lang_of(identifier: str) -> str`: `"doc-fr-12"→"fr"`, `"q-ko-3"→"ko"`; raise `ValueError` nếu sai dạng.
  - `load_corpus(data_dir: Path, langs: Sequence[str]) -> dict[str, dict[str, str]]`: lang → {docid: text}, giữ thứ tự dòng trong file.
  - `load_queries(data_dir: Path, split: str, langs: Sequence[str]) -> dict[str, dict[str, str]]`: lang → {query_id: query}.
  - Fixture `tiny_data(tmp_path) -> Path` trong `conftest.py`: dựng một `data_dir` nhỏ cho `fr` và `hi`:
    - mỗi ngôn ngữ 6 doc, 2 query dev, 2 query test;
    - qrels đúng format TREC `qid Q0 docid 1`, tên file `qrels.mldr-v1.0-{lang}-{split}.tsv`;
    - nội dung chọn sao cho query `q-{lang}-i` chia sẻ từ với đúng doc liên quan, để encoder giả (Task 7) xếp đúng.

- [ ] **Step 1:** Tạo `mgte/requirements.txt` (`transformers>=5.18.0,<5.19`, `huggingface_hub`, `numpy`, `scipy`; không pin torch vì dùng bản có sẵn của Kaggle) và `mgte/requirements-dev.txt` (`numpy`, `scipy`, `pytest`).
- [ ] **Step 2: Viết test fail** trong `test_data.py`:
  - `test_lang_of`: `lang_of("doc-fr-12") == "fr"`, `lang_of("q-ko-3") == "ko"`, `pytest.raises(ValueError)` với `"doc12"`.
  - `test_load_corpus_splits_by_lang(tiny_data)`: có đúng key `{"fr","hi"}`, mỗi ngôn ngữ 6 doc, mọi docid của `"fr"` có tiền tố `doc-fr-`.
  - `test_load_queries_filters_langs(tiny_data)`: `load_queries(tiny_data, "dev", ["fr"])` chỉ có key `"fr"` với 2 query.
- [ ] **Step 3:** Chạy `python -m pytest mgte/tests/test_data.py -v`. Kỳ vọng: FAIL (ImportError).
- [ ] **Step 4:** Viết `config.py` và `data.py` theo Interfaces (đọc jsonl bằng `json`, `encoding="utf-8"`).
- [ ] **Step 5:** Chạy lại test. Kỳ vọng: PASS.
- [ ] **Step 6: Kiểm tra trên dữ liệu thật:** `python -c "from pathlib import Path; from mgte.data import load_corpus; c=load_corpus(Path('clean_data'),['fr','hi','ko']); print({k:len(v) for k,v in c.items()})"`. Kỳ vọng: `{'fr': 10000, 'hi': 3806, 'ko': 6176}`.
- [ ] **Step 7: Commit:** `git add mgte && git commit -m "feat(mgte): config and data loading"`

### Task 2: Biểu diễn sparse (ngữ nghĩa helper của tác giả)

**Files:**
- Create: `mgte/sparse.py`
- Test: `mgte/tests/test_sparse.py`

**Interfaces:**
- Produces:
  - `SparseVec = dict[str, float]`
  - `token_weights_to_dict(weights: Sequence[float], input_ids: Sequence[int], id_to_str: Sequence[str], skip_ids: set[int]) -> SparseVec`: bỏ id thuộc `skip_ids` và trọng số ≤ 0, key là `id_to_str[id]`, lấy max khi trùng key.
  - `build_id_to_str(tokenizer) -> list[str]`: `[tokenizer.decode([i]) for i in range(len(tokenizer))]`, chỉ tính một lần.
  - `skip_ids_of(tokenizer) -> set[int]`: {cls, eos, pad, unk}, bỏ `None`.
  - `sparse_scores(q_vecs: list[SparseVec], d_vecs: list[SparseVec]) -> np.ndarray`: float32 `[nq, nd]` = Σ_{t∈q∩d} w_q·w_d. Dựng vocab chung rồi tính `csr(Q) @ csr(D).T` bằng scipy.

- [ ] **Step 1: Viết test fail:**
  - `test_token_weights_max_and_skip`: `id_to_str=["<s>","a","b","a","</s>"]`, `skip_ids={0,4}`, `weights=[9,0.5,0.0,0.8,9]`, `input_ids=[0,1,2,3,4]` → `{"a": 0.8}` (id 1 và 3 cùng decode thành "a" nên lấy max; "b" có trọng số 0 nên bị bỏ).
  - `test_sparse_scores_matches_bruteforce`: `q=[{"a":1.0,"b":2.0}]`, `d=[{"a":3.0},{"b":0.5,"c":9.0},{}]` → `[[3.0, 1.0, 0.0]]` (`np.testing.assert_allclose`).
  - `test_sparse_scores_empty_vectors` (Review Focus 3): `sparse_scores([{}], [{}, {"a":1.0}])` ra `[[0.0, 0.0]]`, shape `(1,2)`, không raise.
- [ ] **Step 2:** `python -m pytest mgte/tests/test_sparse.py -v`. Kỳ vọng: FAIL.
- [ ] **Step 3:** Viết `mgte/sparse.py`.
- [ ] **Step 4:** Chạy lại test. Kỳ vọng: PASS.
- [ ] **Step 5: Commit:** `git add mgte && git commit -m "feat(mgte): sparse token weights and scoring"`

### Task 3: Tìm kiếm, fusion, chấm điểm, chọn w

**Files:**
- Create: `mgte/evaluate.py`, `mgte/search.py`
- Test: `mgte/tests/test_evaluate.py`, `mgte/tests/test_search.py`

**Interfaces:**
- Consumes: `SparseVec`, `sparse_scores` (Task 2); `PAPER_NDCG10` (Task 1).
- Produces:
  - `Run = dict[str, list[tuple[str, float]]]`: qid → [(docid, score)], đã sắp giảm dần. Định nghĩa trong `evaluate.py`.
  - `evaluate_document_rankings(...)`: **chép nguyên văn** từ cell 2 của `loadDF_and_gradeYpred.ipynb`, có comment ghi nguồn và ngày chép. Không sửa logic.
  - `evaluate_run(run: Run, lang: str, split: str, qrels_dir: Path) -> dict[str, float]`: chuyển `run` sang `{qid: [docid,…]}` rồi gọi hàm trên.
  - `save_run(path: Path, run: Run, meta: dict) -> None`: JSON `{"meta": meta, "run": {qid: [[docid, score], …]}}`, ghi nguyên tử. `load_run(path: Path) -> Run`.
  - `write_results(rows: list[dict], out_dir: Path) -> None`:
    - `rows` có các key `variant, split, lang, nDCG@10, Recall@10, Recall@100, MRR@10`;
    - ghi `results.csv` gồm mọi dòng;
    - ghi `results.md`: bảng test nDCG@10 (hàng = variant theo thứ tự `dense, sparse, hybrid, rerank`; cột = lang), mỗi ô dạng `71.3 (paper 71.0, +0.3)`.
  - `dense_scores(q: np.ndarray, d: np.ndarray) -> np.ndarray`: float32 `q @ d.T`.
  - `hybrid_scores(dense: np.ndarray, sparse: np.ndarray, w: float) -> np.ndarray`: `dense + w*sparse`.
  - `top_k(scores: np.ndarray, query_ids: list[str], doc_ids: list[str], k: int) -> Run`: `np.argsort(-row, kind="stable")` theo từng hàng.
  - `select_w(dense: np.ndarray, sparse: np.ndarray, query_ids, doc_ids, lang: str, qrels_dir: Path, grid, extended_grid, k: int) -> dict`:
    - trả về `{"w": float, "grid": {str(w): ndcg}, "at_edge": bool, "extended": {str(w): ndcg} | None}`;
    - hòa thì lấy w nhỏ nhất;
    - `extended` chỉ được tính khi `at_edge`.

- [ ] **Step 1: Viết test fail** (dùng `tiny_data` để có qrels):
  - `test_evaluate_run_perfect(tiny_data)`: run đặt doc liên quan ở hạng 1 → `nDCG@10 == 100.0`, `MRR@10 == 100.0`.
  - `test_save_load_roundtrip(tmp_path)`: `load_run(save_run(...))` trả lại đúng run; file có key `"meta"`.
  - `test_write_results_md_has_paper_column(tmp_path)`: một dòng `hybrid/test/fr` với `nDCG@10=90.0` → `results.md` chứa `"90.0 (paper 88.6, +1.4)"`.
  - `test_top_k_ties_stable_and_unique` (Review Focus 4): `scores=[[1.0, 1.0, 2.0]]`, `doc_ids=["d0","d1","d2"]`, `k=3` → `["d2","d0","d1"]`, không trùng.
  - `test_hybrid_scores`: `hybrid_scores([[0.5]], [[10.0]], 0.01) == [[0.6]]`.
  - `test_select_w_picks_best_and_flags_edge(tiny_data)`: với mỗi query dev, dense cho doc liên quan 0.0 và một doc không liên quan 0.0095 (các doc khác −1.0); sparse cho doc liên quan 1.0, các doc khác 0.0 → chỉ w = 0.01 đưa doc liên quan lên hạng 1, nên w được chọn là `0.01`, `at_edge is True`, `extended` có đủ 4 key.
- [ ] **Step 2:** `python -m pytest mgte/tests/test_evaluate.py mgte/tests/test_search.py -v`. Kỳ vọng: FAIL.
- [ ] **Step 3:** Viết `evaluate.py`, sau đó `search.py`.
- [ ] **Step 4:** Chạy lại test. Kỳ vọng: PASS.
- [ ] **Step 5: Commit:** `"feat(mgte): search, fusion, w selection and evaluation"`

### Task 4: Encode có cache chạy tiếp được

**Files:**
- Create: `mgte/encode.py`
- Test: `mgte/tests/test_encode.py`

**Interfaces:**
- Consumes: `SparseVec` (Task 2).
- Produces:
  - `Encoder` (Protocol): `encode(texts: list[str]) -> tuple[np.ndarray, list[SparseVec]]`, với dense float32 `[n, dim]` đã normalize.
  - `encode_collection(ids: list[str], texts: list[str], encoder: Encoder, out_dir: Path, chunk_size: int) -> None`:
    - chunk `i` = `ids[i*chunk_size:(i+1)*chunk_size]`, lưu vào `out_dir/chunk_{i:05d}.npz` với các khóa `ids` (mảng str), `dense` (float16), `sparse_json` (chuỗi JSON của list dict);
    - bỏ qua chunk nếu file đã tồn tại **và** `ids` trong file khớp; nếu không khớp thì encode lại và ghi đè;
    - ghi nguyên tử (`.tmp` rồi `os.replace`); file `.tmp` còn sót thì bỏ qua và ghi đè.
  - `load_encoded(out_dir: Path) -> tuple[list[str], np.ndarray, list[SparseVec]]`: nối các chunk theo thứ tự tên file; dense float32.

- [ ] **Step 1: Viết test fail** với `CountingEncoder` (encoder giả, đếm số text đã nhận):
  - `test_encode_roundtrip(tmp_path)`: 5 doc, `chunk_size=2` → có 3 file chunk; `load_encoded` trả lại đúng ids, đúng thứ tự, `dense.shape == (5, dim)`.
  - `test_resume_skips_done_chunks(tmp_path)`: chạy 2 lần → lần 2 encoder nhận 0 text.
  - `test_resume_ignores_tmp_and_mismatched_chunks(tmp_path)` (Review Focus 2): sau lần chạy đầu, xóa chunk 2 và tạo `chunk_00002.npz.tmp` rác, đồng thời ghi đè chunk 0 bằng ids khác → lần 2 encoder nhận đúng 4 text (chunk 0 và chunk 2), và `load_encoded` trả ids đúng.
- [ ] **Step 2:** `python -m pytest mgte/tests/test_encode.py -v`. Kỳ vọng: FAIL.
- [ ] **Step 3:** Viết `mgte/encode.py`.
- [ ] **Step 4:** Chạy lại test. Kỳ vọng: PASS.
- [ ] **Step 5: Commit:** `"feat(mgte): resumable chunked encoding cache"`

### Task 5: Wrapper model, batching, kiểm tra sanity

**Files:**
- Create: `mgte/batching.py` (thuần Python), `mgte/model.py` (torch), `mgte/meta.py`, `mgte/sanity_check.py`
- Test: `mgte/tests/test_batching.py`, `mgte/tests/test_model.py` (dùng `pytest.importorskip("torch")` cho phần cần torch)

**Interfaces:**
- Consumes: `Config` (Task 1); `token_weights_to_dict`, `build_id_to_str`, `skip_ids_of` (Task 2); protocol `Encoder` (Task 4).
- Produces:
  - `tokenize_texts(tokenizer, texts: list[str], max_length: int) -> list[list[int]]`: gọi `tokenizer(texts, truncation=True, max_length=max_length, padding=False)` và trả `input_ids`.
  - `tokenize_pairs(tokenizer, pairs: list[tuple[str, str]], max_length: int) -> list[list[int]]`: gọi `tokenizer([q for q,_ in pairs], [d for _,d in pairs], truncation=True, max_length=max_length, padding=False)`.
  - `length_sorted_batches(lengths: list[int], max_batch_tokens: int) -> list[list[int]]`: sắp index theo độ dài giảm dần, gom tham lam sao cho `len(batch) * max(len trong batch) <= max_batch_tokens`, mỗi batch có ít nhất 1 phần tử. Mọi index xuất hiện đúng một lần.
  - `assert_heads_loaded(loading_info: dict, name: str) -> None` (đặt trong `batching.py` để test không cần torch): raise `RuntimeError` (thông điệp có `name` và các key bị lỗi) nếu `missing_keys`, `unexpected_keys` hoặc `mismatched_keys` khác rỗng.
  - `TRMEncoder(cfg: Config, device: str = "cuda")`, implement `Encoder`:
    - load `AutoTokenizer` và `AutoModelForTokenClassification` với `revision`, `dtype=torch.float16`, `attn_implementation="sdpa"`, `output_loading_info=True`; gọi `assert_heads_loaded` ngay khi load;
    - nếu `cfg.legacy_remote_code` thì dùng revision legacy và `trust_remote_code=True`;
    - `encode`: `tokenize_texts` → `length_sorted_batches` → `tokenizer.pad` → forward với `output_hidden_states=True`;
    - dense = `hidden_states[-1][:,0]`, normalize, trả float32;
    - sparse = `relu(logits).squeeze(-1)` → `token_weights_to_dict`;
    - trả kết quả về đúng thứ tự đầu vào.
  - `CrossEncoderReranker(cfg: Config, device: str = "cuda")`:
    - `score(pairs: list[tuple[str, str]]) -> np.ndarray` (float32 logits, đúng thứ tự đầu vào);
    - dùng `AutoModelForSequenceClassification`, cùng các quy tắc load và batching như trên.
  - `env_meta(cfg: Config) -> dict`: các key `base_model, base_revision, reranker_model, reranker_revision, legacy_remote_code, transformers, torch, gpu, created_at`. Lấy version bằng `importlib.metadata`; trường nào không có thì để `None`.
  - `run_sanity(cfg: Config) -> dict` trong `sanity_check.py`:
    - trả `{"passed": bool, "checks": [...], "meta": env_meta(cfg)}`;
    - mỗi check gồm `name, expected, got, tol, ok`;
    - các giá trị kỳ vọng, chép từ model card và helper:
      - dense (cosine, tol 0.01): query `"what is the capital of China?"` với `["how to implement quick sort in python?", "北京", "快排算法介绍"]` → `[0.3017, 0.7504, 0.3203]`;
      - dense (tol 0.01): query `"中国的首都在哪儿"` với `["what is the capital of China?", "how to implement quick sort in python?", "北京", "快排算法介绍"]` → `[0.8530, 0.2576, 0.7695, 0.3254]`;
      - sparse cùng các cặp đó (tol 0.05) → `[0.0, 0.0, 4.6009, 1.5703]`;
      - reranker (tol 0.02): `[["中国的首都在哪儿","北京"], ["what is the capital of China?","北京"], ["how to implement quick sort in python?","Introduction of quick sort"]]` → `[1.2315, 0.5923, 0.3041]`.

- [ ] **Step 1: Viết test fail** (không cần torch):
  - `test_tokenize_texts_passes_max_length` (Review Focus 1): `FakeTokenizer` ghi lại kwargs; sau `tokenize_texts(tok, ["x"], 8192)` thì `tok.kwargs["max_length"] == 8192` và `tok.kwargs["truncation"] is True`.
  - `test_tokenize_pairs_passes_max_length`: tương tự cho cặp; text_pair được truyền đúng.
  - `test_length_sorted_batches`: `lengths=[10, 8000, 300, 8192]`, `max_batch_tokens=16384` → `[[3, 1], [2, 0]]`; mọi index xuất hiện đúng một lần.
  - `test_length_sorted_batches_oversize_single`: `lengths=[9000]`, `max_batch_tokens=4096` → `[[0]]`.
  - `test_assert_heads_loaded`: `{"missing_keys": ["classifier.weight"], "unexpected_keys": [], "mismatched_keys": []}` → raise `RuntimeError` có chữ `"classifier.weight"`; info toàn rỗng thì không raise.
- [ ] **Step 2:** `python -m pytest mgte/tests/test_batching.py mgte/tests/test_model.py -v`. Kỳ vọng: FAIL.
- [ ] **Step 3:** Viết `batching.py` (gồm `tokenize_*`, `length_sorted_batches`) và `assert_heads_loaded` (trong `batching.py` để test không cần torch; `model.py` import lại). Viết tiếp `model.py`, `meta.py`, `sanity_check.py` (`if __name__ == "__main__"`: in JSON, exit 1 nếu `passed` là False).
- [ ] **Step 4:** Chạy lại test. Kỳ vọng: PASS (phần torch được skip ở local).
- [ ] **Step 5: Commit:** `"feat(mgte): model wrappers, batching and sanity check"`

### Task 6: Rerank có cache chạy tiếp được

**Files:**
- Create: `mgte/rerank.py`
- Test: `mgte/tests/test_rerank.py`

**Interfaces:**
- Consumes: `Run` (Task 3).
- Produces:
  - `Reranker` (Protocol): `score(pairs: list[tuple[str, str]]) -> np.ndarray`.
  - `rerank_run(first_stage: Run, queries: dict[str, str], corpus: dict[str, str], reranker: Reranker, out_dir: Path, chunk_queries: int, top_k: int) -> Run`:
    - lấy qid theo `sorted(first_stage)`, chia thành các chunk `chunk_queries` query, lưu `out_dir/chunk_{i:05d}.json`;
    - nếu chunk đã tồn tại và tập qid khớp thì bỏ qua;
    - ghi nguyên tử;
    - với mỗi query, chỉ chấm `first_stage[qid][:top_k]` rồi sắp giảm dần theo điểm reranker; hòa thì giữ thứ tự của first stage;
    - trả về Run gộp từ mọi chunk.

- [ ] **Step 1: Viết test fail** với `LookupReranker` (reranker giả: điểm = `len(doc)`, có đếm số cặp):
  - `test_rerank_reorders_top_k_only`: first stage có 4 doc, `top_k=3` → output có đúng 3 doc, sắp theo độ dài giảm dần; reranker nhận đúng 3 cặp.
  - `test_rerank_resume`: 3 query, `chunk_queries=2`; chạy 2 lần → lần 2 reranker nhận 0 cặp, kết quả hai lần giống nhau.
- [ ] **Step 2:** `python -m pytest mgte/tests/test_rerank.py -v`. Kỳ vọng: FAIL.
- [ ] **Step 3:** Viết `mgte/rerank.py`.
- [ ] **Step 4:** Chạy lại test. Kỳ vọng: PASS.
- [ ] **Step 5: Commit:** `"feat(mgte): resumable reranking"`

### Task 7: CLI theo giai đoạn và kiểm thử end-to-end

**Files:**
- Create: `mgte/run.py`
- Test: `mgte/tests/test_run.py`

**Interfaces:**
- Consumes: mọi thứ từ Task 1–6.
- Produces:
  - Layout `work_dir`:
    - `sanity.json`
    - `encode/{lang}/{corpus|dev|test}/chunk_*.npz`
    - `runs/{variant}.{lang}.{split}.json` (variant ∈ `dense, sparse, hybrid, rerank`)
    - `rerank_cache/{lang}/chunk_*.json`
    - `results/w_selection.json`
    - `results/rows.json` (danh sách row; mỗi giai đoạn tự cập nhật hoặc thay row của nó)
    - `results/results.csv`, `results/results.md`
  - `stage_sanity(cfg) -> None`: ghi `sanity.json`; raise `SystemExit(1)` nếu fail.
  - `stage_encode(cfg, encoder: Encoder | None = None) -> None`: `None` thì dùng `TRMEncoder(cfg)`. Encode corpus, dev, test cho từng lang trong `cfg.languages`.
  - `stage_search(cfg) -> None`: cho từng lang:
    1. tính dense và sparse score (dev, test) chỉ trên corpus của lang đó;
    2. `select_w` trên dev;
    3. lưu run và metric của `dense/sparse/hybrid` × `dev/test`;
    4. cập nhật `w_selection.json`, `rows.json`, rồi gọi `write_results`.
  - `stage_rerank(cfg, reranker: Reranker | None = None) -> None`: cho từng lang, đọc `runs/hybrid.{lang}.test.json` → `rerank_run` → lưu `runs/rerank.{lang}.test.json` → cập nhật rows và results.
  - `main(argv: list[str] | None = None) -> None`:
    - tham số `--stage {sanity,encode,search,rerank}`, `--data-dir`, `--work-dir`, `--langs` (mặc định cả 3), `--resume-from PATH` (copy cây thư mục vào `work_dir`, file đã có thì không ghi đè), `--legacy-remote-code`;
    - chạy được bằng `python -m mgte.run`.

- [ ] **Step 1: Viết test fail**, dùng `tiny_data` và `BagOfWordsEncoder` (encoder giả: dense là vector hash từ, kích thước 16, đã normalize; sparse `{word: 1.0}`):
  - `test_end_to_end_tiny(tiny_data, tmp_path)`:
    - `cfg = Config(data_dir=tiny_data, work_dir=tmp_path/"w", languages=("fr","hi"), top_k=5, encode_chunk_size=2, rerank_chunk_queries=1)`;
    - chạy `stage_encode(cfg, encoder=BagOfWordsEncoder())`, `stage_search(cfg)`, `stage_rerank(cfg, reranker=LookupReranker())`;
    - kỳ vọng: có đủ 2×3×2 run file cho dense/sparse/hybrid và 2 file `rerank.*.test.json`;
    - `rows.json` có 14 row;
    - `w_selection.json` có key `fr` và `hi`;
    - sparse test nDCG@10 của `fr` bằng 100.0 (fixture được dựng để ra đúng như vậy);
    - mọi run file có `meta.base_revision == cfg.base_revision`.
  - `test_stage_search_keeps_languages_separate` (Review Focus 5): sau khi chạy `stage_search`, mọi docid trong `runs/hybrid.fr.test.json` bắt đầu bằng `doc-fr-`, mọi qid bắt đầu bằng `q-fr-`.
  - `test_main_resume_from_copies(tmp_path)`: `--resume-from` chép một file chunk giả sang `work_dir` và không ghi đè file đã có.
- [ ] **Step 2:** `python -m pytest mgte/tests/test_run.py -v`. Kỳ vọng: FAIL.
- [ ] **Step 3:** Viết `mgte/run.py`.
- [ ] **Step 4:** Chạy toàn bộ: `python -m pytest mgte/tests -v`. Kỳ vọng: tất cả PASS (test cần torch được skip).
- [ ] **Step 5: Commit:** `"feat(mgte): stage runner with end-to-end test"`

### Task 8: Notebook Kaggle, README, và chạy thật

**Files:**
- Create: `mgte/notebooks/01_sanity.ipynb`, `02_encode.ipynb`, `03_search.ipynb`, `04_rerank.ipynb`, `mgte/README.md`, `mgte/.gitignore` (bỏ qua `work/`, `*.npz`, `rerank_cache/`)

**Interfaces:**
- Consumes: `python -m mgte.run` (Task 7).

- [ ] **Step 1: Viết 4 notebook**, mỗi notebook gồm 3 cell:
  1. biến `CODE_DIR`, `DATA_DIR` (dataset Kaggle chứa `clean_data/`), `WORK_DIR="/kaggle/working/work"`, `RESUME_FROM` (output của notebook trước, gắn làm input; để trống ở 01 và 02);
  2. `pip install -q -r $CODE_DIR/mgte/requirements.txt`;
  3. `cd $CODE_DIR && python -m mgte.run --stage <stage> --data-dir $DATA_DIR --work-dir $WORK_DIR [--resume-from $RESUME_FROM]`.

  `02_encode` ghi chú: nếu sắp vượt 12 giờ thì chạy riêng `--langs fr`, sau đó `--langs hi ko`. `03_search` chạy được trên CPU.
- [ ] **Step 2: Viết `mgte/README.md`:**
  - mục đích (đối chiếu với model của teammate và reproduce Table 18);
  - cách đưa code và `clean_data` lên Kaggle;
  - thứ tự 4 notebook và cách nối output thành input;
  - layout `work_dir`;
  - checklist khi lệch số (mục 5.10 của spec);
  - lưu ý Table 5 và Table 18 không nhất quán;
  - bảng kết quả để trống, điền sau khi chạy.
- [ ] **Step 3: Kiểm tra local:** `python -m pytest mgte/tests -v` PASS; `python -m mgte.run --help` in ra đủ 4 stage.
- [ ] **Step 4: Commit:** `"feat(mgte): kaggle notebooks and README"`
- [ ] **Step 5 (người dùng chạy trên Kaggle): 01_sanity.** Kỳ vọng: `sanity.json` có `"passed": true`. Nếu head thiếu key hoặc số lệch thì **dừng lại**: thử `--legacy-remote-code` và báo lại trước khi chạy tiếp.
- [ ] **Step 6 (Kaggle): 02_encode → 03_search → 04_rerank.** Kỳ vọng:
  - `results.md` có đủ 4 hàng × 3 ngôn ngữ;
  - `w_selection.json` có w cho mỗi ngôn ngữ, đều nằm trong lưới chính.
- [ ] **Step 7:**
  - Chép về repo: `results/` (gồm results.csv, results.md, w_selection.json, rows.json) vào `mgte/results/`, và các run file test vào `mgte/results/runs/`.
  - Điền bảng kết quả vào README.
  - Commit: `"results(mgte): MLDR fr/hi/ko reproduction"`.
