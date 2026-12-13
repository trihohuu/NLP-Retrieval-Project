# BGE-M3 trên Kaggle

## MuPLeR

BGE-M3 đạt nDCG@10 trung bình **89.06 Dense**, **76.59 Sparse** và **86.01 Hybrid** trên tập test của 14 ngôn ngữ. Dense dẫn đầu ở 13 ngôn ngữ. Hybrid dẫn đầu ở tiếng Hà Lan (92.92 so với 92.62). [Bảng điểm theo ngôn ngữ](results_mupler/results.md) · [Metrics đầy đủ](results_mupler/metrics.json) · [Cấu hình và phiên bản dữ liệu](results_mupler/manifest.json)

Import [notebook BGE-M3 trên MuPLeR](notebook/BGE-M3-MuPLeR-Kaggle.ipynb) vào Kaggle, bật Internet và chọn GPU T4. Notebook có sẵn code và tự tải cùng revision MuPLeR mà [mGTE](../mgte/README.md#11-mupler) dùng.

Để chạy bằng CLI, dùng các lệnh sau từ thư mục gốc repo trong môi trường BGE-M3 đã cài ở dưới.

```bash
huggingface-cli download eherra/MuPLeR-retrieval --repo-type dataset \
  --revision 5b011e904f56d91e6ee8855000f4496bacf0d0b5 \
  --include '*/test-*.parquet' --local-dir bge_m3/artifacts/mupler/source
python -I mgte/mupler.py --src bge_m3/artifacts/mupler/source \
  --out bge_m3/artifacts/mupler/data
python bge_m3/run.py --dataset mupler --data bge_m3/artifacts/mupler/data \
  --checkpoint-cache bge_m3/artifacts/models --cache-dir bge_m3/artifacts/mupler/cache \
  --runs-dir bge_m3/artifacts/mupler/runs --document-batch-size 8 --query-batch-size 4
```

Chế độ này mặc định chạy test trên 14 ngôn ngữ. Hybrid dùng trọng số BGE-M3 đã dùng cho MLDR (0.2 dense, 0.8 sparse). Mỗi lượt ghi `metrics.json` và `manifest.json`, kèm ranking dense, sparse và hybrid theo ngôn ngữ. Có thể thêm `--languages en --smoke` để kiểm tra pipeline trên một mẫu nhỏ trước.

## Kết quả MLDR

Ba lượt full dùng cùng checkpoint BGE-M3 và giới hạn 8192 token mỗi tài liệu. Bảng ghi nDCG@10 trên tập test theo dạng **kết quả tái lập / kết quả paper**, trên thang 0–100. [Paper v5, Table 3](https://arxiv.org/html/2402.03216v5#S4.T3)

| Ngôn ngữ | Dense | Sparse | Hybrid (Dense + Sparse) |
|---|---:|---:|---:|
| [Hindi](artifacts/hindi/runs/full-20261203T180231-83511f47/paper-comparison.md) | 40.70 / 40.70 | 49.66 / 49.60 | **52.24** / 52.30 |
| [Korean](artifacts/korean/runs/full-20261204T041944-730a79c8/paper-comparison.md) | 42.66 / 42.90 | 47.69 / 47.90 | **52.84** / 53.10 |
| [French](artifacts/french/runs/full-20261204T084947-5f9de3cc/paper-comparison.md) | 73.85 / 73.80 | 82.58 / 82.70 | **84.26** / 84.20 |
| Trung bình ba ngôn ngữ | 52.40 / 52.47 | 59.98 / 60.07 | **63.11** / 63.20 |

Sai lệch lớn nhất là 0.26 điểm nDCG@10. Hybrid đạt điểm cao nhất ở cả ba ngôn ngữ.

### Đối chiếu với script chính thức

Lượt parity trên 24 tài liệu và 4 truy vấn Hindi dev khớp document ID và thứ hạng top 3 ở cả ba phương thức. Sai lệch điểm dưới đây được tính từ các file TREC đã ghi.

| Phương thức | Vị trí khớp ID và hạng | Sai lệch điểm tối đa |
|---|---:|---:|
| Dense | 12/12 | 0.000001 |
| Sparse | 12/12 | 0 |
| Hybrid | 12/12 | 0 |

## Chuẩn bị notebook

Import [kaggle_run.ipynb](notebook/kaggle_run.ipynb) vào Kaggle. Chọn `RUN_MODE` và `LANGUAGE` ở cell đầu. Ví dụ, dùng `RUN_MODE = "full"` và `LANGUAGE = "fr"` để chạy French trên dev và test. Full và parity tự tạo ZIP trong Output. Pilot dùng bộ mẫu Hindi.

Tạo Kaggle Notebook trống, bật Internet và chọn GPU. Gắn một private Dataset có thư mục dự án. Giữ `bge_m3/`, `clean_data/` và `loadDF_and_gradeYpred.ipynb` cạnh nhau. Giải nén hoặc chép vào `/kaggle/working` để cache và kết quả ghi được.

Chạy các đoạn Bash dưới đây trong cell bắt đầu bằng `%%bash`. Thay `/kaggle/working/NLP-Retrieval-Project` nếu bạn đặt dự án ở đường dẫn khác.

```bash
cd /kaggle/working/NLP-Retrieval-Project/bge_m3
python --version
java -version
nvidia-smi
```

Plan pin Python 3.11.11 và OpenJDK 21.0.6. Chuẩn bị môi trường riêng có hai phiên bản này. Trong ví dụ dưới, đặt đường dẫn JDK 21 qua `JAVA_HOME` nếu Java mặc định của notebook khác phiên bản.

```bash
cd /kaggle/working/NLP-Retrieval-Project/bge_m3
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
mkdir -p artifacts
.venv/bin/python -m pip freeze > artifacts/environment.lock.txt
.venv/bin/python -c 'import torch, faiss, pyserini; print(torch.__version__, torch.cuda.get_device_name(0), faiss.__version__)'
```

Nếu dùng JDK hoặc Python riêng, giữ cùng đường dẫn môi trường cho mọi cell. Cấu hình commit và checkpoint đã được pin trong `requirements.txt` và `encode.py`.

## Kiểm tra trước khi chạy dài

Nếu phiên Kaggle đã cài dependency trước khi có pin `openai==1.109.1`, cài lại riêng package này bằng `.venv/bin/python -m pip install openai==1.109.1`, rồi chạy `pip check` và cập nhật `artifacts/environment.lock.txt`. Pyserini 0.44.0 khởi tạo client của encoder OpenAI tùy chọn ngay khi import. Phiên bản SDK đã pin tương thích với chuỗi rỗng mà Pyserini truyền vào. MLDR sparse chạy cục bộ.

```bash
cd /kaggle/working/NLP-Retrieval-Project/bge_m3
BGE_M3_TEST_PYSERINI=1 .venv/bin/python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 .venv/bin/python run.py --languages hi --splits dev --smoke
```

Smoke dùng 4 query có qrels và khoảng 24 tài liệu. Nó đối chiếu dense query và sparse scoring với encoder tham chiếu, rồi chạy cả ba chế độ trên fixture. Khi dùng notebook chấm điểm để kiểm tra lại smoke, trỏ thư mục qrels vào `fixtures/hi/qrels` trong output của lượt đó. Tải checkpoint lần đầu có thể mất thời gian. Khi smoke thành công, chạy parity top-k với script gốc trên cùng fixture Hindi.

```bash
cd /kaggle/working/NLP-Retrieval-Project/bge_m3
git clone https://github.com/FlagOpen/FlagEmbedding.git artifacts/official-flagembedding
git -C artifacts/official-flagembedding checkout d04f7989eeec2c6db4ead7c77ddef656f9c9d3aa
CUDA_VISIBLE_DEVICES=0 BGE_M3_OFFICIAL_ROOT="$PWD/artifacts/official-flagembedding" \
  .venv/bin/python -m unittest discover -s tests -p test_official_parity.py -v
```

Fixture và các TREC run đối chiếu nằm trong `artifacts/parity/`. Nếu test báo lệch, giữ các run này để kiểm tra query, docid và điểm bị lệch.

## Pilot và chạy corpus đầy đủ

```bash
cd /kaggle/working/NLP-Retrieval-Project/bge_m3
CUDA_VISIBLE_DEVICES=0 .venv/bin/python run.py --languages hi --splits dev --pilot
```

Đọc `pilot.json` trong thư mục kết quả. Pilot chọn 150 tài liệu Hindi và ghi peak VRAM, docs/s, tokens/s, thời gian cùng dung lượng cache. CLI chạy trên một T4 cho mỗi lượt và cache của cùng một ngôn ngữ có một writer. Dùng throughput đo được trên một T4 để dự trù quota.

```bash
cd /kaggle/working/NLP-Retrieval-Project/bge_m3
CUDA_VISIBLE_DEVICES=0 .venv/bin/python run.py --languages hi --splits dev test
```

Nếu còn đủ quota sau Hindi, chạy lại lệnh với `--languages ko`, rồi `--languages fr`. Có thể dùng `--languages hi ko fr` khi đủ quota cho một lượt báo cáo chung. Cache corpus dùng lại giữa các split và khi chạy lại với cấu hình tương thích. Lưu `artifacts/cache/` và `artifacts/runs/` vào bộ nhớ tồn tại qua phiên. Khi mở phiên mới, khôi phục cache vào thư mục ghi được rồi trỏ `--cache-dir` tới đó.

## Đọc kết quả

ZIP lượt full Hindi tải từ Kaggle nằm tại `bge_m3/artifacts/artifacts.zip`. Kết quả tạo ở máy local nằm trong `artifacts/runs/`.

- `<split>/<lang>/<mode>.json` chứa mapping query ID sang danh sách document ID dùng cho notebook chấm điểm chung.
- `<mode>.scores.jsonl.gz` chứa một dòng cho mỗi hit, gồm rank, điểm cuối và điểm thành phần dense/sparse.
- `metrics.json` có bốn metric theo ngôn ngữ và split. Macro ba ngôn ngữ xuất hiện khi cùng lượt chạy có đủ ba ngôn ngữ.
- `paper-comparison.md` báo cáo nDCG@10 test và Delta so với Table 3 v5 cho lượt đầy đủ ở 8192 token.
- `manifest.json` ghi revision, precision, hash dữ liệu và trạng thái complete hoặc partial.

Tùy chọn sau baseline. Chạy Hindi dev lần lượt với `--document-max-length 512` và `2048`, rồi lấy kết quả 8192 từ baseline. Mỗi độ dài có cache corpus riêng. Query luôn giới hạn ở 512 token.
