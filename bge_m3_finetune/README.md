# BGE-M3 Unified Fine-Tuning Reproduction on MLDR (with & without SKD)

Tái lập giai đoạn **Unified Fine-tuning** của **BGE-M3** ([M3-Embedding, ACL 2024 Findings](https://aclanthology.org/2024.findings-acl.137/)) từ checkpoint trước fine-tuning `BAAI/bge-m3-unsupervised`, so sánh có đối chứng giữa:
- **Branch A (không SKD)**: tối ưu loss nhãn cứng $L_0$.
- **Branch B50 (có Self-Knowledge Distillation, $\alpha = 0.50$)**: học chung $210$ bước đầu, bật SKD từ bước $211 \to 600$ với teacher tách gradient $\text{softmax}(E)$.

Đánh giá trên **MLDR** (`hi`, `ko`, `fr`, `nDCG@10 × 100`, `doc_max_len = 8.192`).

---

## 1. Yêu cầu hệ thống & Phiên bản ghim cứng (Setup Environment)

- **Python**: `>= 3.10` theo [`pyproject.toml`](pyproject.toml).
- **Phần cứng**:
  - **Huấn luyện + Đánh giá**: GPU NVIDIA CUDA (đã chạy nghiệm thu trên **Google Colab NVIDIA L4 24 GB**, `bf16` khi train, `fp16` + SDPA khi eval; RAM hệ thống `>= 16 GB`, khuyến nghị `>= 32 GB`; dung lượng đĩa trống `>= 25 GB`). Với GPU `16 GB` (như T4), chạy kèm `--fp16 --sub-batch-size 1`.
  - **Kiểm tra unit test & bootstrap kết quả**: chỉ cần **CPU**, không cần GPU.
- **Các phiên bản & revision được ghim cứng**:
  - `FlagEmbedding`: commit [`897baa67c0ffddbfccf4e6776ff55310d67809d4`](https://github.com/FlagOpen/FlagEmbedding/tree/897baa67c0ffddbfccf4e6776ff55310d67809d4)
  - Checkpoint khởi tạo: `BAAI/bge-m3-unsupervised` @ `46f03bc86361cf88102b0b517b36c8259f2946b1`
  - Tập dữ liệu: `Shitao/MLDR` @ `d67138e705d963e346253a80e59676ddb418810a`
  - Thư viện chính (`requirements-colab.txt` / `requirements.txt`): `huggingface_hub>=0.23.0,<1.0.0`, `transformers>=4.40.0,<5.0.0`, `datasets>=2.18.0,<4.0.0`, `accelerate>=0.29.0,<2.0.0`, `numpy>=1.26.0,<3.0.0`, `scipy>=1.11.0,<2.0.0`, `tqdm>=4.66.0`.

Các file requirements ghim revision FlagEmbedding và quy định khoảng phiên bản cho dependency. Colab dùng PyTorch CUDA có sẵn. [`run_config.json`](results/l4_600_20261218_main/run_config.json) và [`train_telemetry.json`](results/l4_600_20261218_main/logs/train_telemetry.json) xác nhận NVIDIA L4 và BF16 khi train nhưng chưa lưu phiên bản Python/PyTorch/Transformers/CUDA cụ thể của lượt này. Dùng lệnh kiểm tra môi trường ở phần CLI để ghi nhớ các phiên bản cho lượt tái lập mới.

### Setup trên Google Colab (Khuyên dùng — môi trường chạy tham chiếu)
Notebook [`notebooks/04_l4_600.ipynb`](notebooks/04_l4_600.ipynb) tự động xử lý phần cài đặt môi trường trong **Cell 2**:
1. Chọn **Runtime → Change runtime type → L4 GPU** (24 GB).
2. Mount Google Drive tại `/content/drive/MyDrive/BGE-M3` để lưu checkpoint/cache phòng ngắt phiên.
3. Nếu chưa có bản `repo` trên Drive, Cell 2 tự `git clone --depth 1 https://github.com/trihohuu/NLP-Retrieval-Project.git` vào `/content/NLP-Retrieval-Project` và trỏ `WORK_DIR` vào `bge_m3_finetune/`.
4. Cài `FlagEmbedding@897baa67` bằng `--no-deps` (giữ nguyên PyTorch CUDA có sẵn của Colab, tránh xung đột phiên bản CUDA/cuDNN) và cài gói nội bộ `pip install -q --no-deps -e .`:
   ```bash
   pip install -q --no-deps git+https://github.com/FlagOpen/FlagEmbedding.git@897baa67c0ffddbfccf4e6776ff55310d67809d4
   pip install -q --no-deps -e .
   ```
5. Chạy toàn bộ kiểm thử trong `tests/` trước khi tải dữ liệu hoặc chạy pilot.

### Setup trên máy Linux GPU độc lập (CLI)
```bash
git clone https://github.com/trihohuu/NLP-Retrieval-Project.git
cd NLP-Retrieval-Project/bge_m3_finetune

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt  # bao gồm FlagEmbedding @ 897baa67c0ffddbfccf4e6776ff55310d67809d4
python -m pip install --no-deps -e .

# Kiểm tra commit FlagEmbedding đã cài và GPU/runtime
python -c "import json; from importlib.metadata import distribution; commit = json.loads(distribution('FlagEmbedding').read_text('direct_url.json'))['vcs_info']['commit_id']; assert commit == '897baa67c0ffddbfccf4e6776ff55310d67809d4', commit; print('FlagEmbedding commit:', commit)"
python -c "import sys, torch, transformers, FlagEmbedding, bge_m3_repro; print('Python:', sys.version.split()[0], 'PyTorch:', torch.__version__, 'Transformers:', transformers.__version__, 'CUDA build:', torch.version.cuda, 'CUDA available:', torch.cuda.is_available())"
nvidia-smi

# Chạy toàn bộ unit & integration test (gồm cả test PyTorch + FlagEmbedding)
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 2. Cấu hình thí nghiệm đã khóa (`l4_600_20261218_main`)

| Thành phần | Giá trị |
|---|---|
| **Khởi tạo** | `BAAI/bge-m3-unsupervised` (`46f03bc86361cf88102b0b517b36c8259f2946b1`), khởi tạo mới `sparse_linear` và `colbert_linear` |
| **Dữ liệu train** | `Shitao/MLDR` (`d67138e705d963e346253a80e59676ddb418810a`), `4.800` query đã lọc rò rỉ (`1.600`/tiếng `hi`, `ko`, `fr`), `manifest_sha256: 3e144bc9708c95edfaa8e092dddc5ac15e379b5288497263b81f392343abb466` |
| **Negative / query** | `7` negative cố định + `1` positive (`train_group_size = 8`) + in-batch negatives (`2` query cùng tiếng × `8` passage = `16` passage/forward) |
| **Batch & Độ dài train** | `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 4` (**8 query/update**), `sub_batch_size = 2`, `query_max_len = 512`, `passage_max_len = 512` |
| **Lịch tối ưu** | AdamW (`lr = 1e-5`, `weight_decay = 0.01`, `clip_norm = 1.0`, `temperature = 0.02`), `total_updates = 600`, `warmup_ratio = 0.08` (**48** bước), `split_ratio = 0.35` (**210** bước chung) |
| **Loss & Trọng số** | $E = D + 0.3\,S + M$; $L_0 = (\text{CE}_D + 0.1\,\text{CE}_S + \text{CE}_M + \text{CE}_E)/4$; $L_{\text{KD}} = (\text{KL}_D + 0.1\,\text{KL}_S + \text{KL}_M)/3$; **A**: $L_0$ (`0` SKD forward); **B50**: $0.5\,L_0 + 0.5\,L_{\text{KD}}$ (`1.560` SKD forward) |
| **Giao thức Eval** | MLDR `dev` (`600` query = `200`/tiếng, tách cố định `100` chọn + `100` kiểm tra/tiếng, `dev_split_sha256: ff879286eef83baaf17c754bc5fa4bd050369511de1e3de0069cc0adf792bb42`), `query_max_len = 512`, `doc_max_len = 8.192`, `Hybrid All = 0.15 D + 0.50 S_raw + 0.35 M` trên Dense top-200 |

**Quy trình tách nhánh.** `split_update = ceil(600 × 0.35) = 210`. Sau 210 optimizer update chung, cả Branch A và Branch B50 tiếp tục từ cùng checkpoint `shared/step_0210`, gồm trạng thái model, optimizer, scheduler và vị trí dữ liệu. Branch A dùng $L_0$, Branch B50 dùng $0.5 L_0 + 0.5 L_{KD}$ từ optimizer update 211 đến 600. Tổng cộng thực hiện $210 + 390 + 390 = 990$ update. Với 4 microbatch/update, telemetry kiểm chứng 0 SKD forward ở A và 1.560 SKD forward ở B50. Xem [`train_m3.py`](src/bge_m3_repro/train_m3.py) và [`train_telemetry.json`](results/l4_600_20261218_main/logs/train_telemetry.json).

---

## 3. Kết quả đã kiểm chứng (`results/l4_600_20261218_main/`)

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

Δ = B50 − A được tính trên điểm từng query trước khi lấy trung bình theo ngôn ngữ và macro, rồi mới làm tròn khi hiển thị. Ví dụ Dense có A = 41.20312975 và B50 = 41.24726218, nên Δ = +0.04413242 (hiển thị +0.04). Điểm gốc và khoảng tin cậy được lưu đầy đủ trong [`comparison_report.json`](results/l4_600_20261218_main/comparison_report.json).

*(Trên toàn bộ **600 truy vấn dev** `dev_all_600`: Dense `40.76` vs `40.77` (`+0.01`), Sparse `8.27` vs `8.21` (`-0.06`), ColBERT `42.60` vs `42.30` (`-0.31`), Hybrid All `37.38` vs `38.11` (`+0.73`, 95% CI `[-0.54, +1.97]`).)*

- **Thời gian chạy thực tế trên L4**: Train `990` update hết **`7.053,18 s` (~`1,96 giờ`)**; Eval `8.192` hết **`7.750,10 s` (~`2,15 giờ`)** cho A và **`7.768,48 s` (~`2,16 giờ`)** cho B50.

---

## 4. Hướng dẫn Reproduce

### Cách A: Chạy Notebook trên Google Colab (Khuyên dùng)
1. Mở [`notebooks/04_l4_600.ipynb`](notebooks/04_l4_600.ipynb) trên Google Colab (chọn GPU **L4**).
2. Ở **Cell 1**, giữ nguyên cấu hình mặc định (`TOTAL_UPDATES = 600`, `WARMUP_RATIO = 0.08`, `SPLIT_RATIO = 0.35`, `LEARNING_RATE = 1e-5`, `BATCH_SIZE = 2`, `GRAD_ACCUM = 4`, `SKD_ALPHA = 0.50`, `WALL_CLOCK_BUDGET_HOURS = 12.0`).
   - `SUB_BATCH_SIZE = 1`, `PROBE_SUB_BATCH_2 = True` là cấu hình đầu notebook. Pilot của lượt tham chiếu chọn `sub_batch_size = 2` và khóa `doc_max_len = 8192` (xem [pilot_decision.json](results/l4_600_20261218_main/pilot/pilot_decision.json)).
   - Đặt `RUN_ID` mới cho lượt tái lập độc lập; dùng lại cùng ID nếu tiếp tục lượt chạy bị gián đoạn.
3. Chạy tuần tự **Cell 1 → Cell 7**:
   - **Cell 1–2**: Gắn Drive, tự clone repo & cài env, chạy unit tests, tải `Shitao/MLDR`, tạo manifest 4.800 query sạch và khóa `dev_split_manifest.json`.
   - **Cell 3 (Pilot)**: Đo tốc độ train 2 nhánh (`sub_batch_size` 1 vs 2), kiểm tra tương đương loss/gradient với `FlagEmbedding` (`fp32_equivalence` + `bfloat16`), benchmark eval 2 lượt và khóa `U = 600`, `doc_max_len = 8.192`.
   - **Cell 4 (Train)**: Huấn luyện `shared` (`1..210`), tách `branch_a` (`211..600`) và `branch_b` (`211..600`), tự resume từ checkpoint trên Drive nếu bị ngắt kết nối.
   - **Cell 5–7 (Eval & Report)**: Pre-tokenize dev ở `8.192`, chạy streaming eval 3 tiếng `hi/ko/fr`, kiểm tra parity `compute_score <= 0.05`, kiểm tra đủ 600 query & top-200 Dense, xuất `comparison_300_test.csv`, `comparison_600_all.csv`, `comparison_report.json` và `report.md`.

### Cách B: Chạy CLI trên Linux GPU (từng bước hoặc tự động)
Chạy trọn gói bằng [`scripts/reproduce_l4_600.py`](scripts/reproduce_l4_600.py):
```bash
# Kiểm tra cấu hình không cần GPU
python scripts/reproduce_l4_600.py --dry-run

# Chạy toàn bộ: tải MLDR -> tạo manifest -> train shared/A/B50 -> eval 8192 -> xuất report
python scripts/reproduce_l4_600.py --work-dir runs/l4_600_repro
```
*(Nếu chạy trên GPU 16 GB như T4 không có BF16 gốc, thêm `--fp16 --sub-batch-size 1`.)*

### Output và checkpoint

- Notebook lưu run trong `/content/drive/MyDrive/BGE-M3/runs/l4_600_20261218/<RUN_ID>/`; CLI lưu trong `--work-dir` (ví dụ `runs/l4_600_repro/`).
- Checkpoint ở `checkpoints/shared/step_0210`, `checkpoints/branch_a/step_0600` và `checkpoints/branch_b/step_0600`. Kết quả theo query và tổng hợp theo nhánh nằm ở `eval/branch_a/`, `eval/branch_b/`.
- `dev_split_manifest.json`, `comparison_300_test.csv`, `comparison_600_all.csv`, `comparison_report.json` và `report.md` nằm tại gốc thư mục run. Notebook còn lưu `pilot/pilot_decision.json` và các train log trong `logs/`.
- [Bộ kết quả tham chiếu trong Git](results/l4_600_20261218_main/) chứa báo cáo, điểm per-query, cấu hình và telemetry. Checkpoint model được tạo trong quá trình huấn luyện.

### Cách C: Kiểm tra lại bảng số liệu & test trên CPU (không cần GPU)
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
