# NLP-Retrieval-Project

Dự án thực nghiệm **Multilingual Dense / Sparse / Multi-Vector / Hybrid Retrieval** trên bộ dữ liệu **MLDR** (`hi`, `ko`, `fr`) và **MuPLeR**.

## 1. Giới thiệu và mục tiêu

**BGE-M3** là mô hình embedding của BAAI, hỗ trợ hơn 100 ngôn ngữ và ba phương thức truy hồi trong cùng một mô hình. Dense so sánh embedding của toàn văn bản, Sparse sử dụng trọng số các token, còn Multi-Vector (ColBERT) so khớp ở mức token. Mô hình hỗ trợ đầu vào dài đến 8.192 token. [Paper BGE-M3](https://arxiv.org/abs/2402.03216v5)

Phạm vi tái lập và mở rộng của nhóm gồm:

- Đánh giá checkpoint BGE-M3 gốc trên MLDR tiếng Pháp, Hindi và Hàn, đối chiếu nDCG@10 của Dense, Sparse và Hybrid với Table 3 của paper.
- Mở rộng đánh giá sang MuPLeR (14 ngôn ngữ) bằng cấu hình baseline và khảo sát độ nhạy trọng số Hybrid trên tiếng Pháp của hai dataset.
- Tái lập giai đoạn Unified Fine-tuning ở quy mô 4.800 query MLDR, so sánh hai nhánh có/không có Self-Knowledge Distillation (SKD).

## 2. Cấu trúc Repository

| Thư mục | Nội dung | Tài liệu chi tiết |
|---|---|---|
| [`bge_m3/`](bge_m3/) | Đánh giá checkpoint gốc `BAAI/bge-m3` trên Kaggle (MLDR `test` & MuPLeR) | [`bge_m3/README.md`](bge_m3/README.md) |
| [`mgte/`](mgte/) | Đánh giá `mGTE` trên MLDR `fr/hi/ko` & MuPLeR | [`mgte/README.md`](mgte/README.md) |
| [`bge_m3_finetune/`](bge_m3_finetune/) | **Tái lập Unified Fine-Tuning BGE-M3 (không SKD vs SKD $\alpha=0.50$) từ `BAAI/bge-m3-unsupervised` trên Google Colab L4** | [`bge_m3_finetune/README.md`](bge_m3_finetune/README.md) |
| [`notebooks/`](notebooks/) & [`src/`](src/) | Khung notebook và mã nguồn dùng chung của nhóm, hiện chưa triển khai | — |
| [`ThanhVien3_slides/`](ThanhVien3_slides/) | Slide báo cáo BM25, Metrics, MLDR | — |

## 3. Quick Start

```bash
git lfs install
git clone https://github.com/trihohuu/NLP-Retrieval-Project.git
cd NLP-Retrieval-Project
git lfs pull
```

Cần Git LFS để lấy `clean_data/corpus.jsonl` (~746 MB). Dùng môi trường riêng cho từng pipeline vì các phiên bản Transformers khác nhau. Mở README con tương ứng để cài đặt và chạy notebook hoặc CLI.

| Thực nghiệm | Hướng dẫn chạy | Kết quả đã lưu |
|---|---|---|
| BGE-M3, MLDR và MuPLeR | [BGE-M3 README](bge_m3/README.md) | [MLDR](bge_m3/artifacts/), [MuPLeR](bge_m3/results_mupler/) |
| BGE-M3 Hybrid Weight Sensitivity (fr) | [Hướng dẫn chạy](bge_m3/README.md#hybrid-weight-sensitivity-tiếng-pháp) | [CSV và biểu đồ](bge_m3/results_hybrid_sensitivity/) |
| BGE-M3 Fine-tuning (A vs B50) | [Fine-tuning README](bge_m3_finetune/README.md) | [Báo cáo L4](bge_m3_finetune/results/l4_600_20261218_main/report.md) |

[Project summary](docs/project_summary.md) tổng hợp kết quả baseline, thời gian thực nghiệm MuPLeR và phân tích độ nhạy trọng số Hybrid.

## 4. Dataset và tiền xử lý

| Dataset | Ngôn ngữ sử dụng | Quy mô trong thực nghiệm | Nguồn dữ liệu |
|---|---|---|---|
| MLDR (Multilingual Long-Document Retrieval) | `fr`, `hi`, `ko` | Corpus lần lượt 10.000, 3.806, 6.176 tài liệu. Mỗi ngôn ngữ có 200 query dev và 200 query test. Fine-tuning chọn 1.600 query train/ngôn ngữ. | [Shitao/MLDR](https://huggingface.co/datasets/Shitao/MLDR/tree/d67138e705d963e346253a80e59676ddb418810a) (`d67138e`, revision dùng cho fine-tuning) |
| MuPLeR (Multilingual Parallel Legal Retrieval) | `el`, `en`, `es`, `fi`, `fr`, `it`, `lt`, `lv`, `nl`, `pl`, `pt`, `sk`, `sl`, `sv` | Mỗi ngôn ngữ có 10.000 passage pháp luật EU và 200 query test; tổng 140.000 passage, 2.800 query. | [eherra/MuPLeR-retrieval](https://huggingface.co/datasets/eherra/MuPLeR-retrieval) @ `5b011e904f56d91e6ee8855000f4496bacf0d0b5` |

**Quy trình chuẩn bị dữ liệu**

1. **MLDR baseline:** Lấy dữ liệu đã chuẩn bị trong [`clean_data/`](clean_data/) bằng Git LFS. Corpus ở `corpus.jsonl` có `docid`, `text`; `dev.jsonl` và `test.jsonl` có `query_id`, `query`; `qrels/` chứa TSV `qid Q0 docid relevance`. Truy hồi riêng theo từng ngôn ngữ. [`data.py`](bge_m3/data.py) kiểm tra ID, corpus, query và qrels trước khi chạy.
2. **MuPLeR:** Notebook tự tải các Parquet ở revision đã ghi và gọi [`mupler.py`](mgte/mupler.py) để kiểm tra liên kết query–document, thêm tiền tố ngôn ngữ vào ID, ghi `corpus.jsonl`, `test.jsonl`, `qrels/` và `source.json`. MuPLeR chỉ có tập test. Xem [notebook](bge_m3/notebook/BGE-M3-MuPLeR-Kaggle.ipynb) và [hướng dẫn tải/chuyển đổi bằng CLI](bge_m3/README.md#mupler).
3. **MLDR fine-tuning:** [`prepare_mldr_cli.py`](bge_m3_finetune/src/bge_m3_repro/prepare_mldr_cli.py) tải MLDR gốc, loại query trùng hoặc rò rỉ từ dev/test và lọc passage liên quan đến các tập đánh giá. Tạo manifest 4.800 query (mỗi query 1 positive và 7 negative) với seed 42. Sau đó khóa tập kiểm tra gồm 300 query tách từ 600 query MLDR dev; đối chiếu [manifest train](bge_m3_finetune/results/l4_600_20261218_main/manifest_meta.json) và [manifest dev split](bge_m3_finetune/results/l4_600_20261218_main/dev_split_manifest.json).

Các kết quả baseline được chấm bằng nDCG@10, Recall@10, Recall@100 và MRR@10 theo qrels, với nDCG@10 là chỉ số chính trong bảng cuối README. Số lượng dữ liệu đối chiếu từ [MLDR manifest](bge_m3/artifacts/french/runs/full-20261204T084947-5f9de3cc/manifest.json), [MuPLeR manifest](bge_m3/results_mupler/manifest.json) và manifest fine-tuning.

## 5. Tái lập BGE-M3 Unified Fine-Tuning & SKD (`bge_m3_finetune/`)

Phần thực nghiệm này khởi tạo từ checkpoint trước fine-tuning **`BAAI/bge-m3-unsupervised`**, huấn luyện đối chứng **Branch A (không SKD)** và **Branch B50 (có SKD, $\alpha = 0.50$ từ bước 211)** trên `4.800` truy vấn MLDR đã lọc rò rỉ (`1.600`/tiếng `hi`, `ko`, `fr`), sau đó đánh giá đầy đủ `600` truy vấn MLDR `dev` ở `doc_max_len = 8.192`.

Hai nhánh dùng chung 210 optimizer update đầu (`split_ratio = 0.35`, `total_updates = 600`). Cả hai phục hồi cùng checkpoint `shared/step_0210` và tiếp tục từ bước 211 đến 600, với SKD chỉ được bật ở Branch B50. Xem [log huấn luyện](bge_m3_finetune/results/l4_600_20261218_main/logs/train_telemetry.json).

### 5.1. Yêu cầu môi trường

- **Python**: `>= 3.10` theo [`pyproject.toml`](bge_m3_finetune/pyproject.toml). Colab sử dụng PyTorch CUDA có sẵn.
- **Phiên bản ghim cứng**:
  - `FlagEmbedding` @ commit `897baa67c0ffddbfccf4e6776ff55310d67809d4`
  - Model khởi tạo: `BAAI/bge-m3-unsupervised` @ `46f03bc86361cf88102b0b517b36c8259f2946b1`
  - Dataset: `Shitao/MLDR` @ `d67138e705d963e346253a80e59676ddb418810a`
  - Các gói phụ thuộc trong [`bge_m3_finetune/requirements.txt`](bge_m3_finetune/requirements.txt): `torch>=2.1.0`, `transformers>=4.40.0,<5.0.0`, `datasets>=2.18.0,<4.0.0`, `accelerate>=0.29.0,<2.0.0`, `huggingface_hub>=0.23.0,<1.0.0`, `numpy>=1.26.0,<3.0.0`, `scipy>=1.11.0,<2.0.0`, `tqdm>=4.66.0`.

Lượt fine-tuning L4 đã lưu GPU và precision, còn phiên bản PyTorch/Transformers/CUDA cụ thể chưa được ghi trong log. Lệnh kiểm tra môi trường dưới đây in các phiên bản của lượt tái lập mới.

### 5.2. Thiết lập & chạy trên Google Colab (Khuyên dùng — khớp môi trường NVIDIA L4 24 GB)
1. Mở notebook **[`bge_m3_finetune/notebooks/04_l4_600.ipynb`](bge_m3_finetune/notebooks/04_l4_600.ipynb)** trên Google Colab, chọn **Runtime → Change runtime type → L4 GPU** (hoặc GPU tương thích `>= 16 GB`).
2. Chạy lần lượt **Cell 1 → Cell 7**. Ở **Cell 2**, notebook tự động:
   - Mount Google Drive (`/content/drive/MyDrive/BGE-M3`) để lưu checkpoint/cache và hỗ trợ resume nếu bị ngắt phiên.
   - `git clone` repo này về `/content/NLP-Retrieval-Project` (nếu Drive chưa có sẵn thư mục `repo`).
   - Cài `FlagEmbedding@897baa67` bằng `--no-deps` (giữ nguyên PyTorch CUDA có sẵn của Colab) và cài package `bge_m3_finetune` ở chế độ editable (`pip install -q --no-deps -e .`).
   - Chạy bộ test kiểm chứng trong `bge_m3_finetune/tests/` trước khi tải `Shitao/MLDR` và chạy pilot/train/eval.

### 5.3. Thiết lập & chạy bằng CLI trên máy Linux GPU

Từ thư mục gốc repo đã clone ở Quick Start:

```bash
cd bge_m3_finetune

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt  # bao gồm FlagEmbedding @ 897baa67c0ffddbfccf4e6776ff55310d67809d4
python -m pip install --no-deps -e .
python -c "import json; from importlib.metadata import distribution; commit = json.loads(distribution('FlagEmbedding').read_text('direct_url.json'))['vcs_info']['commit_id']; assert commit == '897baa67c0ffddbfccf4e6776ff55310d67809d4', commit; print('FlagEmbedding commit:', commit)"
python -c "import torch, transformers; print('PyTorch:', torch.__version__, 'Transformers:', transformers.__version__, 'CUDA build:', torch.version.cuda, 'CUDA available:', torch.cuda.is_available())"

# 1. Chạy unit & integration tests
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py" -v

# 2. Chạy trọn quy trình: tải MLDR -> tạo manifest -> train shared/A/B50 -> eval 8192 -> xuất báo cáo
python scripts/reproduce_l4_600.py --work-dir runs/l4_600_repro
```
*(Nếu dùng GPU `16 GB` không có BF16 gốc như T4, thêm `--fp16 --sub-batch-size 1`.)*

### 5.4. Kiểm tra lại kết quả & test trên CPU (không cần GPU)

Từ thư mục gốc repo, dùng môi trường fine-tuning đã cài ở trên:

```bash
cd bge_m3_finetune
source .venv/bin/activate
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

## 6. Tài liệu tham khảo

- Chen et al. (2024), [M3-Embedding](https://aclanthology.org/2024.findings-acl.137/) (Findings of ACL 2024). Đối chiếu kết quả MLDR theo [arXiv v5, Table 3](https://arxiv.org/html/2402.03216v5#S4.T3).
- [Mã nguồn FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) và checkpoint Hugging Face đã ghim theo revision trong dự án: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181), [BAAI/bge-m3-unsupervised](https://huggingface.co/BAAI/bge-m3-unsupervised/tree/46f03bc86361cf88102b0b517b36c8259f2946b1).
- Enevoldsen et al. (2025), [MMTEB: Massive Multilingual Text Embedding Benchmark](https://arxiv.org/abs/2502.13595), tài liệu tham khảo được dẫn trong dataset card MuPLeR. Liên kết tải MLDR và MuPLeR có trong bảng dataset ở trên.

## 7. Main Results

### 7.1. BGE-M3 baseline

nDCG@10 trên tập test, thang điểm 0–100. Hybrid sử dụng 0.2 Dense / 0.8 Sparse.

| Dataset | Phạm vi | Dense | Sparse | Hybrid |
|---|---|---:|---:|---:|
| MLDR | [fr](bge_m3/artifacts/french/runs/full-20261204T084947-5f9de3cc/metrics.json) | 73.85 | 82.58 | **84.26** |
| MLDR | [hi](bge_m3/artifacts/hindi/runs/full-20261203T180231-83511f47/metrics.json) | 40.70 | 49.66 | **52.24** |
| MLDR | [ko](bge_m3/artifacts/korean/runs/full-20261204T041944-730a79c8/metrics.json) | 42.66 | 47.69 | **52.84** |
| MLDR | Macro 3 ngôn ngữ | 52.40 | 59.98 | **63.11** |
| MuPLeR | fr | **83.91** | 67.78 | 80.48 |
| MuPLeR | [Macro 14 ngôn ngữ](bge_m3/results_mupler/metrics.json) | **89.06** | 76.59 | 86.01 |

Macro MLDR là trung bình đều theo ba ngôn ngữ từ metrics gốc. [Kết quả theo từng ngôn ngữ MuPLeR](bge_m3/results_mupler/results.md).

### 7.2. Hybrid Weight Sensitivity (fr)

Dùng score Dense/Sparse top-1000 đã lưu, thay đổi trọng số Dense α và Sparse 1 − α. Bảng nDCG@10 trên tập test tiếng Pháp hiển thị ba chữ số thập phân để thể hiện chênh lệch nhỏ giữa các cấu hình.

| α (Dense) | Sparse | MLDR | MuPLeR |
|---:|---:|---:|---:|
| 0.1 | 0.9 | 83.633 | 75.293 |
| 0.2 | 0.8 | 84.260 | 80.484 |
| 0.3 | 0.7 | **84.264** | 83.515 |
| 0.4 | 0.6 | 84.231 | 85.782 |
| 0.5 | 0.5 | 83.930 | 87.067 |
| 0.6 | 0.4 | 82.298 | **87.285** |
| 0.7 | 0.3 | 80.725 | 87.082 |
| 0.8 | 0.2 | 79.710 | 85.512 |
| 0.9 | 0.1 | 77.127 | 84.996 |

Trên MuPLeR tiếng Pháp, α = 0.6 đạt nDCG@10 cao hơn cấu hình gốc α = 0.2 khoảng 6.80 điểm. Kết luận giới hạn ở độ nhạy trên tập test đã đánh giá. [CSV gốc](bge_m3/results_hybrid_sensitivity/sensitivity.csv) · [Biểu đồ](bge_m3/results_hybrid_sensitivity/sensitivity.png).

### 7.3. BGE-M3 Unified Fine-Tuning A vs B50 (`l4_600_20261218_main`)

Trên tập kiểm tra chính **`dev_test_300`** (`100` truy vấn/tiếng, bootstrap `10.000` lần, `seed = 42`, `doc_max_len = 8.192`, `nDCG@10 × 100`):

| Phương thức (Macro) | Branch A (không SKD) | Branch B50 (SKD $\alpha=0.50$) | $\Delta$ (`B50 − A`) | 95% CI |
|---|---:|---:|---:|---|
| **Dense** | 41.20 | 41.25 | +0.04 | `[-0.77, +0.85]` |
| **Sparse** | 8.53 | 8.76 | +0.22 | `[-1.28, +1.68]` |
| **Multi-Vector (ColBERT)** | 43.17 | 42.40 | -0.78 | `[-1.80, +0.20]` |
| **Hybrid All** (`0.15 D + 0.50 S + 0.35 M`) | **38.30** | **38.60** | **+0.30** | `[-1.27, +1.86]` |

Δ = B50 − A được tính từ điểm gốc chưa làm tròn, rồi mới hiển thị với hai chữ số thập phân. Ví dụ Dense có Δ thực tế +0.04413242, được hiển thị là +0.04. [Số liệu đầy đủ](bge_m3_finetune/results/l4_600_20261218_main/comparison_report.json)

Xem báo cáo đầy đủ, bảng `600` truy vấn, log huấn luyện và cấu hình tại [`bge_m3_finetune/README.md`](bge_m3_finetune/README.md) và [`bge_m3_finetune/results/l4_600_20261218_main/report.md`](bge_m3_finetune/results/l4_600_20261218_main/report.md).
