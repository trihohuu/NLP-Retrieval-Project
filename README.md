# NLP-Retrieval-Project

Dự án thực nghiệm **Multilingual Dense / Sparse / Multi-Vector / Hybrid Retrieval** trên bộ dữ liệu **MLDR** (`hi`, `ko`, `fr`) và **MuPLeR**.

## 1. Cấu trúc Repository

| Thư mục | Nội dung | Tài liệu chi tiết |
|---|---|---|
| [`bge_m3/`](bge_m3/) | Đánh giá checkpoint gốc `BAAI/bge-m3` trên Kaggle (MLDR `test` & MuPLeR) | [`bge_m3/README.md`](bge_m3/README.md) |
| [`mgte/`](mgte/) | Đánh giá `mGTE` trên MLDR `fr/hi/ko` & MuPLeR | [`mgte/README.md`](mgte/README.md) |
| [`bge_m3_finetune/`](bge_m3_finetune/) | **Tái lập Unified Fine-Tuning BGE-M3 (không SKD vs SKD $\alpha=0.50$) từ `BAAI/bge-m3-unsupervised` trên Google Colab L4** | [`bge_m3_finetune/README.md`](bge_m3_finetune/README.md) |
| [`notebooks/`](notebooks/) & [`src/`](src/) | Pipeline & notebook dùng chung của nhóm (`01_prepare_data` → `07_analysis`) | — |
| [`ThanhVien3_slides/`](ThanhVien3_slides/) | Slide báo cáo BM25, Metrics, MLDR | — |

---

## 2. Tái lập BGE-M3 Unified Fine-Tuning & SKD (`bge_m3_finetune/`)

Phần thực nghiệm này khởi tạo từ checkpoint trước fine-tuning **`BAAI/bge-m3-unsupervised`**, huấn luyện đối chứng **Branch A (không SKD)** và **Branch B50 (có SKD, $\alpha = 0.50$ từ bước 211)** trên `4.800` truy vấn MLDR đã lọc rò rỉ (`1.600`/tiếng `hi`, `ko`, `fr`), sau đó đánh giá đầy đủ `600` truy vấn MLDR `dev` ở `doc_max_len = 8.192`.

### 2.1. Yêu cầu môi trường & Setup Environment

- **Python**: `>= 3.10` (đã kiểm chứng trên `3.10.12`)
- **Phiên bản ghim cứng**:
  - `FlagEmbedding` @ commit `897baa67c0ffddbfccf4e6776ff55310d67809d4`
  - Model khởi tạo: `BAAI/bge-m3-unsupervised` @ `46f03bc86361cf88102b0b517b36c8259f2946b1`
  - Dataset: `Shitao/MLDR` @ `d67138e705d963e346253a80e59676ddb418810a`
  - Các gói phụ thuộc trong [`bge_m3_finetune/requirements.txt`](bge_m3_finetune/requirements.txt): `torch>=2.1.0`, `transformers>=4.40.0,<5.0.0`, `datasets>=2.18.0,<4.0.0`, `accelerate>=0.29.0,<2.0.0`, `huggingface_hub>=0.23.0,<1.0.0`, `numpy>=1.26.0,<3.0.0`, `scipy>=1.11.0,<2.0.0`, `tqdm>=4.66.0`.

#### Thiết lập & chạy trên Google Colab (Khuyên dùng — khớp môi trường NVIDIA L4 24 GB)
1. Mở notebook **[`bge_m3_finetune/notebooks/04_l4_600.ipynb`](bge_m3_finetune/notebooks/04_l4_600.ipynb)** trên Google Colab, chọn **Runtime → Change runtime type → L4 GPU** (hoặc GPU tương thích `>= 16 GB`).
2. Chạy lần lượt **Cell 1 → Cell 7**. Ở **Cell 2**, notebook tự động:
   - Mount Google Drive (`/content/drive/MyDrive/BGE-M3`) để lưu checkpoint/cache và hỗ trợ resume nếu bị ngắt phiên.
   - `git clone` repo này về `/content/NLP-Retrieval-Project` (nếu Drive chưa có sẵn thư mục `repo`).
   - Cài `FlagEmbedding@897baa67` bằng `--no-deps` (giữ nguyên PyTorch CUDA có sẵn của Colab) và cài package `bge_m3_finetune` ở chế độ editable (`pip install -q --no-deps -e .`).
   - Chạy bộ test kiểm chứng trong `bge_m3_finetune/tests/` trước khi tải `Shitao/MLDR` và chạy pilot/train/eval.

#### Thiết lập & chạy bằng CLI trên máy Linux GPU
```bash
git clone https://github.com/trihohuu/NLP-Retrieval-Project.git
cd NLP-Retrieval-Project/bge_m3_finetune

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .

# 1. Chạy unit & integration tests
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py" -v

# 2. Chạy trọn quy trình: tải MLDR -> tạo manifest -> train shared/A/B50 -> eval 8192 -> xuất báo cáo
python scripts/reproduce_l4_600.py --work-dir runs/l4_600_repro
```
*(Nếu dùng GPU `16 GB` không có BF16 gốc như T4, thêm `--fp16 --sub-batch-size 1`.)*

#### Kiểm tra nhanh kết quả & test trên CPU (< 5 giây, không cần GPU)
```bash
cd NLP-Retrieval-Project/bge_m3_finetune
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

### 2.2. Tóm tắt kết quả đã kiểm chứng (`l4_600_20261218_main`)

Trên tập kiểm tra chính **`dev_test_300`** (`100` truy vấn/tiếng, bootstrap `10.000` lần, `seed = 42`, `doc_max_len = 8.192`, `nDCG@10 × 100`):

| Phương thức (Macro) | Branch A (không SKD) | Branch B50 (SKD $\alpha=0.50$) | $\Delta$ (`B50 − A`) | 95% CI |
|---|---:|---:|---:|---|
| **Dense** | 41.20 | 41.25 | +0.04 | `[-0.77, +0.85]` |
| **Sparse** | 8.53 | 8.76 | +0.22 | `[-1.28, +1.68]` |
| **Multi-Vector (ColBERT)** | 43.17 | 42.40 | -0.78 | `[-1.80, +0.20]` |
| **Hybrid All** (`0.15 D + 0.50 S + 0.35 M`) | **38.30** | **38.60** | **+0.30** | `[-1.27, +1.86]` |

Xem báo cáo đầy đủ, bảng `600` truy vấn, log huấn luyện và cấu hình tại [`bge_m3_finetune/README.md`](bge_m3_finetune/README.md) và [`bge_m3_finetune/results/l4_600_20261218_main/report.md`](bge_m3_finetune/results/l4_600_20261218_main/report.md).
