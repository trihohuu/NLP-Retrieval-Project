# BGE-M3 Unified Fine-Tuning Reproduction on MLDR (with & without SKD)

Tái lập giai đoạn **Unified Fine-tuning** của **BGE-M3** ([M3-Embedding, ACL 2024 Findings](https://aclanthology.org/2024.findings-acl.137/)) từ checkpoint trước fine-tuning `BAAI/bge-m3-unsupervised`, so sánh có đối chứng giữa:
- **Branch A (không SKD)**: tối ưu loss nhãn cứng $L_0$.
- **Branch B50 (có Self-Knowledge Distillation, $\alpha = 0.50$)**: học chung $210$ bước đầu, bật SKD từ bước $211 \to 600$ với teacher tách gradient $\text{softmax}(E)$.

Đánh giá trên **MLDR** (`hi`, `ko`, `fr`, `nDCG@10 × 100`, `doc_max_len = 8.192`).

---

## 1. Cấu hình thí nghiệm đã khóa (`l4_600_20261218_main`)

| Thành phần | Giá trị |
|---|---|
| **Khởi tạo** | `BAAI/bge-m3-unsupervised` (revision `46f03bc86361cf88102b0b517b36c8259f2946b1`), khởi tạo mới `sparse_linear` và `colbert_linear` |
| **FlagEmbedding** | Commit `897baa67c0ffddbfccf4e6776ff55310d67809d4` |
| **Dữ liệu train** | `Shitao/MLDR` (`d67138e705d963e346253a80e59676ddb418810a`), `4.800` query đã lọc rò rỉ (`1.600`/tiếng `hi`, `ko`, `fr`), `manifest_sha256: 3e144bc9708c95edfaa8e092dddc5ac15e379b5288497263b81f392343abb466` |
| **Negative / query** | `7` negative cố định + `1` positive (`train_group_size = 8`) + in-batch negatives (`2` query cùng tiếng × `8` passage = `16` passage/forward) |
| **Batch & Độ dài train** | `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 4` (**8 query/update**), `sub_batch_size = 2`, `query_max_len = 512`, `passage_max_len = 512` |
| **Lịch tối ưu** | AdamW (`lr = 1e-5`, `weight_decay = 0.01`, `clip_norm = 1.0`, `temperature = 0.02`), `total_updates = 600`, `warmup_ratio = 0.08` (**48** bước), `split_ratio = 0.35` (**210** bước chung) |
| **Loss & Trọng số** | $E = D + 0.3\,S + M$; $L_0 = (\text{CE}_D + 0.1\,\text{CE}_S + \text{CE}_M + \text{CE}_E)/4$; $L_{\text{KD}} = (\text{KL}_D + 0.1\,\text{KL}_S + \text{KL}_M)/3$; **A**: $L_0$ (`0` SKD forward); **B50**: $0.5\,L_0 + 0.5\,L_{\text{KD}}$ (`1.560` SKD forward) |
| **Giao thức Eval** | MLDR `dev` (`600` query = `200`/tiếng, tách cố định `100` chọn + `100` kiểm tra/tiếng, `dev_split_sha256: ff879286eef83baaf17c754bc5fa4bd050369511de1e3de0069cc0adf792bb42`), `query_max_len = 512`, `doc_max_len = 8.192`, `Hybrid All = 0.15 D + 0.50 S_raw + 0.35 M` trên Dense top-200 |
| **GPU & Độ chính xác** | Google Colab **NVIDIA L4** (`22.03 GiB` VRAM), `bf16` + gradient checkpointing (train), `fp16` + SDPA (eval) |

---

## 2. Kết quả đã kiểm chứng (`results/l4_600_20261218_main/`)

Toàn bộ log, cấu hình, điểm từng query và báo cáo gốc nằm tại [`results/l4_600_20261218_main/report.md`](results/l4_600_20261218_main/report.md).

### Tập kiểm tra chính (`dev_test_300`: 100 truy vấn/tiếng, 300 tổng, bootstrap 10.000 lần, seed 42)

| Phương thức (Macro) | Chỉ số | Branch A (không SKD) | Branch B50 (SKD α=0,50) | Δ (`B50 − A`) | 95% CI |
|---|---|---:|---:|---:|---|
| **Dense** | nDCG@10 × 100 | 41.20 | 41.25 | +0.04 | `[-0.77, +0.85]` |
| **Sparse** | nDCG@10 × 100 | 8.53 | 8.76 | +0.22 | `[-1.28, +1.68]` |
| **Multi-Vector (ColBERT)** | nDCG@10 × 100 | 43.17 | 42.40 | -0.78 | `[-1.80, +0.20]` |
| **Dense + Sparse** | nDCG@10 × 100 | 27.60 | 27.75 | +0.15 | `[-1.44, +1.72]` |
| **Hybrid All** (chính) | nDCG@10 × 100 | **38.30** | **38.60** | **+0.30** | `[-1.27, +1.86]` |
| **Dense Recall@200** | Recall@200 × 100 | 76.33 | 76.00 | -0.33 | `[-1.67, +1.00]` |

*(Trên toàn bộ **600 truy vấn dev** `dev_all_600`: Dense `40.76` vs `40.77` (`+0.01`), Sparse `8.27` vs `8.21` (`-0.06`), ColBERT `42.60` vs `42.30` (`-0.31`), Hybrid All `37.38` vs `38.11` (`+0.73`, 95% CI `[-0.54, +1.97]`).)*

- **Thời gian chạy thực tế trên L4**: Train `990` update hết **`7.053,18 s` (~`1,96 giờ`)**; Eval `8.192` hết **`7.750,10 s` (~`2,15 giờ`)** cho A và **`7.768,48 s` (~`2,16 giờ`)** cho B50.

---

## 3. Hướng dẫn Reproduce bằng Notebook (Google Colab)

1. Mở trực tiếp notebook reproduction chính: **[`notebooks/04_l4_600.ipynb`](notebooks/04_l4_600.ipynb)** trên Google Colab (chọn **Runtime → Change runtime type → L4 GPU**, hoặc GPU tương thích >= 16 GB).
2. Chạy lần lượt từ **Cell 1 → Cell 7**:
   - **Cell 1–2**: Gắn Google Drive (`/content/drive/MyDrive/BGE-M3`), tự `git clone https://github.com/trihohuu/NLP-Retrieval-Project.git` (nếu chưa có sẵn bản trên Drive), cài đặt `FlagEmbedding@897baa67` (`--no-deps`), chạy toàn bộ unit/integration test (`tests/`), tự tải `Shitao/MLDR` (`d67138e7`) và tạo manifest 4.800 query sạch (`manifest_sha256: 3e144bc9...`) kèm khóa chia dev `dev_split_manifest.json` (`ff879286...`).
   - **Cell 3 (Pilot)**: Đo tốc độ & VRAM hai nhánh (`sub_batch_size = 1` và `2`), kiểm tra tương đương loss/gradient với `FlagEmbedding` (`fp32_equivalence` + `bfloat16`), đo benchmark eval 2 lượt và khóa `U = 600`, `doc_max_len = 8.192`.
   - **Cell 4 (Train)**: Huấn luyện `shared` (`1..210`), rồi tách `branch_a` (`211..600`) và `branch_b` (`211..600`), hỗ trợ tự động resume từ checkpoint trên Drive (`step_0150/0210/0300/0450/0600`).
   - **Cell 5–7 (Eval & Report)**: Pre-tokenize MLDR `dev` ở `8.192` token, chạy streaming eval cả 3 tiếng `hi`, `ko`, `fr` (kiểm tra parity `compute_score <= 0.05`), kiểm tra đủ 600 query & top-200 Dense, và xuất `comparison_300_test.csv`, `comparison_600_all.csv`, `comparison_report.json`, `report.md` vào `MyDrive/BGE-M3/runs/l4_600_20261218/<RUN_ID>/`.

### Kiểm tra nhanh bảng số liệu & test từ máy CPU cục bộ (< 5 giây)

```bash
cd bge_m3_finetune
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -c '
import json
from pathlib import Path
from bge_m3_repro.l4_600 import build_l4_comparison_report

r = Path("results/l4_600_20261218_main")
split = json.loads((r / "dev_split_manifest.json").read_text())
pq_a = json.loads((r / "eval/branch_a/per_query_scores.json").read_text())
pq_b = json.loads((r / "eval/branch_b/per_query_scores.json").read_text())
rep = build_l4_comparison_report(pq_a, pq_b, split, doc_max_len=8192, n_resamples=10000, seed=42)
print(json.dumps(rep["primary_hybrid_all_300"], indent=2))
'
```
