# Tổng quan dự án truy hồi văn bản đa ngôn ngữ

Dự án tái lập kết quả **BGE-M3** và **mGTE** trên MLDR, sau đó dùng cấu hình đã chốt để đánh giá hai pipeline trên MuPLeR. Cả hai dùng checkpoint có sẵn và truy hồi trong từng ngôn ngữ. Các thí nghiệm đo chất lượng xếp hạng tài liệu, từ truy hồi dense, sparse và hybrid đến bước xếp hạng lại bằng reranker của mGTE.

- **MLDR** — BGE-M3 hybrid dẫn đầu trong ba biến thể BGE-M3 ở cả ba ngôn ngữ. Với mGTE, rerank top 100 của `hybrid_id` đạt nDCG@10 cao nhất ở cả ba ngôn ngữ.
- **MuPLeR** — BGE-M3 dense đạt **89.06** nDCG@10 trung bình trên 14 ngôn ngữ. Với mGTE, `rerank_id` đạt **79.08**, tăng **3.76 điểm** so với dense. Hybrid cho kết quả thấp hơn dense theo trung bình của cả hai pipeline trên benchmark này.
- **Độ nhạy trọng số Hybrid (tiếng Pháp)** — Khi tăng trọng số dense của BGE-M3 từ 0.2 lên 0.6, nDCG@10 trên MuPLeR tăng từ **80.48 lên 87.29** (+6.80 điểm), trong khi trên MLDR giảm từ 84.26 xuống 82.30. Kết quả cho thấy độ nhạy với trọng số khác nhau giữa hai dataset trên tập test tiếng Pháp.

## 1. Dữ liệu và giao thức đánh giá

| Benchmark | Phạm vi | Dữ liệu mỗi ngôn ngữ | Cách dùng các split |
| --- | --- | --- | --- |
| MLDR | Truy hồi tài liệu dài bằng tiếng Pháp (`fr`), Hindi (`hi`) và Hàn (`ko`) | 10.000 / 3.806 / 6.176 tài liệu theo thứ tự fr / hi / ko. Mỗi ngôn ngữ có 200 query dev và 200 query test | Chọn trọng số hybrid của mGTE trên dev. Báo cáo điểm đối chiếu paper trên test. `train.jsonl` có sẵn nhưng các pipeline đánh giá dùng checkpoint đã huấn luyện |
| MuPLeR | Truy hồi passage pháp luật EU thuộc DGT-Acquis, với query sinh bằng LLM. Gồm `el en es fi fr it lt lv nl pl pt sk sl sv` | 10.000 passage và 200 query test, mỗi query có một passage liên quan. Tổng cộng 140.000 passage và 2.800 query | Chỉ có test. BGE-M3 giữ hệ số hybrid của MLDR, mGTE dùng lại `w = 0.001` đã chọn cho `hybrid_id` trên MLDR dev |

MLDR được lưu trong [`clean_data/`](../clean_data/). Corpus khoảng 746 MB được quản lý bằng Git LFS. `corpus.jsonl` chứa `docid` và `text`, còn các file query chứa `query_id` và `query`. Qrels là TSV bốn cột `qid Q0 docid relevance`, chia theo ngôn ngữ và split. README mGTE ghi nhận dữ liệu fr/hi/ko đã được đối chiếu với `Shitao/MLDR` tại revision `d67138e705d963e346253a80e59676ddb418810a`. [Ghi chú kiểm tra dữ liệu](../mgte/README.md#8-checklist-khi-kết-quả-lệch-nhiều-so-với-paper-spec-510)

MuPLeR được tải từ `eherra/MuPLeR-retrieval` tại revision `5b011e904f56d91e6ee8855000f4496bacf0d0b5`. [`mgte/mupler.py`](../mgte/mupler.py) đọc Parquet và sinh corpus/query JSONL cùng qrels TSV theo định dạng dùng chung. [Thông tin snapshot và số dòng](../mgte/results_mupler/source.json) · [Thiết kế MuPLeR](../mgte/docs/2026-12-12-mgte-mupler-design.md)

Hai pipeline dùng cùng quy tắc chấm theo qrels. **nDCG@10** đo chất lượng thứ tự ở 10 hạng đầu và có tính đến độ liên quan. **Recall@10** và **Recall@100** đo tỷ lệ tài liệu liên quan tìm được trong top 10 và 100. **MRR@10** lấy nghịch đảo vị trí của kết quả liên quan đầu tiên trong top 10. Điểm được tính trung bình trên query có qrels rồi đưa về thang 0–100. Các dòng macro trong tài liệu này lấy trung bình đều theo ngôn ngữ. [Notebook chấm chung](../loadDF_and_gradeYpred.ipynb) · [BGE-M3 evaluator](../bge_m3/evaluate.py) · [mGTE evaluator](../mgte/evaluate.py)

## 2. Hai pipeline

| Thành phần | BGE-M3 | mGTE |
| --- | --- | --- |
| Checkpoint truy hồi | `BAAI/bge-m3` | `Alibaba-NLP/gte-multilingual-base` |
| Encode | FlagEmbedding, tài liệu tối đa 8192 token và query 512 token. Dense query dùng FP32, tài liệu và sparse query dùng FP16 | Dense dùng CLS chuẩn hóa L2, sparse lấy ReLU của logit theo token. Giới hạn 8192 token, FP16 với SDPA |
| Dense | Tích vô hướng trên ma trận embedding | Tích vô hướng trên ma trận embedding |
| Sparse | Trọng số từ vựng theo token ID, lượng tử hóa bằng `ceil(100 × weight)`. Tìm kiếm theo impact với Pyserini/Lucene | Tích vô hướng sparse qua ma trận CSR. `sparse` gộp theo chuỗi token đã decode, `sparse_q` lượng tử hóa biến thể đó, `sparse_id` gộp theo token ID rồi lượng tử hóa |
| Hybrid | Hợp ứng viên top 1000 từ dense và sparse, tính `α × dense + (1 − α) × (sparse_impact / 10000)` rồi lấy top 1000. Trọng số gốc là α = 0.2. Điểm thành phần thiếu được tính là 0 | Tính `dense + w × sparse` với mỗi tài liệu rồi lấy top 100. Trên MLDR, chọn `w` riêng cho từng ngôn ngữ và biến thể theo nDCG@10 dev |
| Rerank | Các run hiện có gồm dense, sparse và hybrid | `Alibaba-NLP/gte-multilingual-reranker-base` chấm lại top 100 của `hybrid` hoặc `hybrid_id` trên test, xuất `rerank` hoặc `rerank_id` |

Trên MLDR, mGTE duyệt `w` trong lưới `0.001, 0.002, 0.003, 0.005, 0.007, 0.01` và chọn giá trị nhỏ nhất nếu hòa điểm. Cặp `sparse_id`/`hybrid_id` được chọn cho báo cáo chính vì macro nDCG@10 dev của `sparse_id` đạt **73.03**, so với **71.73** của `sparse_q`. Cả ba ngôn ngữ đều chọn `w = 0.001` cho `hybrid_id`. [README mGTE](../mgte/README.md) · [Trọng số đã chọn](../mgte/results/w_selection_id.json)

## 3. Kết quả đã lưu

### MLDR — nDCG@10 trên test

Mỗi ô ghi **kết quả dự án / kết quả paper**. BGE-M3 đối chiếu Table 3 của paper v5, mGTE đối chiếu Table 18 theo cùng ngôn ngữ. Mỗi pipeline bám theo giao thức tái lập riêng, gồm cách tính điểm hybrid, giới hạn query và số ứng viên. Bảng so sánh kết quả của toàn pipeline trong từng cấu hình. [BGE-M3 README](../bge_m3/README.md#kết-quả-mldr) · [mGTE MLDR](../mgte/results/results.md)

| Pipeline | Biến thể | fr | hi | ko |
| --- | --- | ---: | ---: | ---: |
| BGE-M3 | Dense | 73.85 / 73.80 | 40.70 / 40.70 | 42.66 / 42.90 |
| BGE-M3 | Sparse | 82.58 / 82.70 | 49.66 / 49.60 | 47.69 / 47.90 |
| BGE-M3 | Hybrid | **84.26** / 84.20 | **52.24** / 52.30 | **52.84** / 53.10 |
| mGTE | Dense | 76.2 / 76.2 | 45.1 / 45.2 | 46.7 / 46.7 |
| mGTE | `sparse_id` | 88.4 / 88.4 | 61.0 / 61.0 | 64.3 / 64.2 |
| mGTE | `hybrid_id` | 88.4 / 88.6 | 61.0 / 61.6 | 64.3 / 64.6 |
| mGTE | `rerank_id` | **91.1** / 89.6 | **70.7** / 67.8 | **76.8** / 71.1 |

Sai lệch BGE-M3 so với paper tối đa **0.26 điểm**. Lượt đối chiếu trên 24 tài liệu và 4 query Hindi dev cũng khớp ID và thứ hạng top 3 với script chính thức ở cả ba biến thể. Với mGTE, dense và `sparse_id` bám sát paper, còn `rerank_id` cao hơn Table 18 khoảng **1.5 / 2.9 / 5.7 điểm** theo thứ tự fr / hi / ko. Báo cáo mGTE có thêm năm biến thể dùng để khảo sát ảnh hưởng của cách gộp token, lượng tử hóa và nguồn ứng viên rerank. [BGE-M3 parity](../bge_m3/README.md#đối-chiếu-với-script-chính-thức) · [Bảng đầy đủ của mGTE](../mgte/results/results.md)

### MuPLeR — trung bình 14 ngôn ngữ trên test

| Pipeline | Biến thể | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| BGE-M3 | Dense | **89.06** | 96.68 | 99.11 | 86.59 |
| BGE-M3 | Sparse | 76.59 | 85.25 | 94.14 | 73.82 |
| BGE-M3 | Hybrid | 86.01 | 93.25 | 98.21 | 83.67 |
| mGTE | Dense | 75.32 | 88.00 | 96.86 | 71.25 |
| mGTE | `sparse_id` | 68.54 | 78.61 | 90.00 | 65.34 |
| mGTE | `hybrid_id` | 68.57 | 78.68 | 90.07 | 65.35 |
| mGTE | `rerank_id` | **79.08** | 86.68 | 90.07 | 76.60 |

BGE-M3 dense có nDCG@10 cao nhất trong các biến thể BGE-M3 ở 13/14 ngôn ngữ. Ngoại lệ là tiếng Hà Lan, nơi hybrid đạt 92.92 so với 92.62 của dense. Với mGTE, rerank tăng **10.51 điểm nDCG@10** so với danh sách ứng viên `hybrid_id` và giữ nguyên Recall@100 vì chỉ đổi thứ tự trong cùng tập top 100. Dense của mGTE có Recall@100 cao hơn `hybrid_id` trên benchmark này. [BGE-M3 theo ngôn ngữ](../bge_m3/results_mupler/results.md) · [BGE-M3 metrics](../bge_m3/results_mupler/metrics.json) · [mGTE theo ngôn ngữ](../mgte/results_mupler/results.md) · [mGTE metrics gốc](../mgte/results_mupler/rows.json)

### Phân tích độ nhạy trọng số Hybrid của BGE-M3 — tiếng Pháp (`fr`)

Thực nghiệm sử dụng 200 query test và 10.000 tài liệu tiếng Pháp trên mỗi dataset. Duyệt α từ 0.1 đến 0.9, bước 0.1, theo công thức hybrid ở mục 2. Sử dụng trực tiếp điểm số Dense/Sparse top-1000 đã lưu, cùng cơ chế fusion, chuẩn hóa sparse và evaluator của BGE-M3. Qrels của cả hai dataset khớp SHA-256 ghi trong manifest gốc. Ở α = 0.2, toàn bộ ranking và bốn metrics đều khớp lượt chạy gốc (84.2602 trên MLDR, 80.4841 trên MuPLeR).

| α (Dense) | Trọng số Sparse | MLDR nDCG@10 | MuPLeR nDCG@10 |
| ---: | ---: | ---: | ---: |
| 0.1 | 0.9 | 83.633 | 75.293 |
| 0.2 | 0.8 | 84.260 | 80.484 |
| 0.3 | 0.7 | **84.264** | 83.515 |
| 0.4 | 0.6 | 84.231 | 85.782 |
| 0.5 | 0.5 | 83.930 | 87.067 |
| 0.6 | 0.4 | 82.298 | **87.285** |
| 0.7 | 0.3 | 80.725 | 87.082 |
| 0.8 | 0.2 | 79.710 | 85.512 |
| 0.9 | 0.1 | 77.127 | 84.996 |

![Độ nhạy trọng số Hybrid của BGE-M3 trên tập test tiếng Pháp](../bge_m3/results_hybrid_sensitivity/sensitivity.png)

Để đối chiếu với các phương pháp truy hồi đơn lẻ, BGE-M3 Dense/Sparse đạt lần lượt **73.85 / 82.58** trên MLDR và **83.91 / 67.78** trên MuPLeR tiếng Pháp.

- **MLDR** có kết quả ổn định trong khoảng α = 0.2–0.4. Điểm cao nhất quan sát được tại α = 0.3 chỉ cao hơn trọng số gốc khoảng 0.004 điểm. Khi α tăng lên 0.9, nDCG@10 giảm xuống 77.13.
- **MuPLeR** cho điểm cao nhất quan sát được tại α = 0.6, đạt 87.29, tăng 6.80 điểm so với trọng số gốc và 3.37 điểm so với Dense riêng lẻ. Điểm số tương đối ổn định ở khoảng α = 0.5–0.7.

Kết quả ủng hộ giả thuyết rằng cấu hình gốc 0.2 Dense / 0.8 Sparse chưa phù hợp với MuPLeR tiếng Pháp. Trọng số α = 0.6 cho điểm cao nhất trong các cấu hình đã thử trên tập test này. Kết luận giới hạn ở độ nhạy trọng số trên tập test tiếng Pháp của hai dataset.

[Script thực nghiệm](../bge_m3/hybrid_weight_sensitivity.py) · [Bảng CSV](../bge_m3/results_hybrid_sensitivity/sensitivity.csv) · [Biểu đồ PNG](../bge_m3/results_hybrid_sensitivity/sensitivity.png)

### Thời gian thực nghiệm MuPLeR

| Pipeline | Phạm vi | Thời gian |
| --- | --- | ---: |
| BGE-M3 | Encoding, retrieval và tính metrics trên 14 ngôn ngữ | ~57 phút 34 giây |
| mGTE | Encoding, retrieval và reranking trên 14 ngôn ngữ | ~30 phút xử lý ước tính |

Thời gian BGE-M3 được khôi phục từ archive Kaggle `bge-m3-mupler-full-20261213T100400-f64fd49b.zip`, với thời điểm tạo run 10:04:00 UTC và thời điểm ghi manifest cuối 11:01:34 UTC ngày 13/12/2026. Thời gian này bao gồm toàn bộ benchmark sau khi tạo thư mục run. Với mGTE, các mốc trong metadata và run đã lưu cho phép ước tính encoding ~11 phút, retrieval ~1 phút và reranking ~18 phút. Khoảng cách từ lúc hoàn thành encode ngôn ngữ đầu tiên đến lúc lưu kết quả cuối là khoảng 2 giờ 33 phút, gồm cả khoảng chờ giữa các giai đoạn. Hai con số trên có cách đo khác nhau. [Metadata mGTE](../mgte/results_mupler/meta.json)

## 4. Chạy lại thí nghiệm

**Chuẩn bị.** Chạy `git lfs pull` để lấy corpus MLDR nếu checkout chỉ có con trỏ LFS. Các run đã lưu sử dụng môi trường Kaggle có GPU. Dùng môi trường Python riêng cho từng pipeline vì chúng pin các phiên bản Transformers khác nhau. Các lệnh bên dưới chạy từ thư mục gốc repo.

### BGE-M3

Cài [`bge_m3/requirements.txt`](../bge_m3/requirements.txt). Cấu hình tái lập dùng Python 3.11, OpenJDK 21 cho Pyserini, PyTorch `2.5.1+cu121`, Transformers `4.46.3` và checkpoint BGE-M3 revision `5617a9f61b028005a4858fdac845db406aefb181`.

```sh
python bge_m3/run.py --data clean_data --cache-dir bge_m3/artifacts/cache --checkpoint-cache bge_m3/artifacts/models --runs-dir bge_m3/artifacts/runs --languages hi --splits dev --smoke
python bge_m3/run.py --data clean_data --cache-dir bge_m3/artifacts/cache --checkpoint-cache bge_m3/artifacts/models --runs-dir bge_m3/artifacts/runs --languages fr hi ko --splits dev test
```

Smoke chạy một mẫu Hindi dev trước khi chạy corpus đầy đủ. CLI còn có `--pilot` để đo chi phí chạy và `--document-max-length 512|2048|8192` để thay đổi giới hạn tài liệu. Với MuPLeR, dùng notebook đã chuẩn bị hoặc quy trình CLI tải snapshot, chuyển đổi dữ liệu rồi chạy `--dataset mupler`. [Hướng dẫn BGE-M3](../bge_m3/README.md) · [Notebook MLDR](../bge_m3/notebook/kaggle_run.ipynb) · [Notebook MuPLeR](../bge_m3/notebook/BGE-M3-MuPLeR-Kaggle.ipynb)

Để lặp lại phân tích độ nhạy Hybrid bằng các score và qrels đã lưu, cài Matplotlib trong môi trường Python và chọn thư mục output mới. Script kiểm tra SHA-256 của qrels và kiểm chứng α = 0.2 trước khi xuất kết quả.

```sh
python bge_m3/hybrid_weight_sensitivity.py --output bge_m3/artifacts/hybrid_sensitivity_rerun
```

Các tùy chọn `--mldr-run`, `--mupler-run`, `--mldr-qrels` và `--mupler-qrels` dùng để chỉ định lại vị trí dữ liệu khi cần.

### mGTE

Cài [`mgte/requirements.txt`](../mgte/requirements.txt) với PyTorch hỗ trợ CUDA. Run đã lưu dùng Transformers `5.18.0`, PyTorch `2.11.0+cu130` và Tesla T4. Revision của model truy hồi và reranker lần lượt là `6dde5e2ebcac02a5459a3cf310346901fa1dc8ff` và `9ba3cad4568fc0c9299265c963d1eb11df23840d`. [Cấu hình mGTE](../mgte/config.py)

```sh
python -m mgte.run --stage sanity --data-dir clean_data --work-dir work/mgte-mldr
python -m mgte.run --stage encode --data-dir clean_data --work-dir work/mgte-mldr
python -m mgte.run --stage search --data-dir clean_data --work-dir work/mgte-mldr
python -m mgte.run --stage rerank --data-dir clean_data --work-dir work/mgte-mldr --rerank-source hybrid_id
```

`sanity` kiểm tra model trước khi encode. `encode` ghi cache theo chunk, `search` truy hồi và chấm điểm, `rerank` xếp lại ứng viên trên test. Khi chạy qua nhiều phiên, dùng `--resume-from` để nối output cũ. Với MuPLeR, dùng data dir đã chuyển đổi, work dir riêng, truyền đủ 14 mã cho `--langs` và thêm `--no-dev` cho encode, search, rerank. [Hướng dẫn mGTE](../mgte/README.md) · [Luồng notebook theo stage](../mgte/notebooks/)

## 5. Vị trí mã, kiểm thử và kết quả

| Đường dẫn | Nội dung |
| --- | --- |
| [`bge_m3/run.py`](../bge_m3/run.py), [`bge_m3/`](../bge_m3/) | Điểm vào CLI, đọc dữ liệu, encode/cache, dense search, sparse impact search, fusion và chấm điểm |
| [`mgte/run.py`](../mgte/run.py), [`mgte/`](../mgte/) | Điều phối theo stage, cấu hình model, encode/cache, sparse scoring, chọn trọng số, rerank và chấm điểm |
| [`bge_m3/artifacts/`](../bge_m3/artifacts/) | Các run MLDR và MuPLeR đã lưu theo ngôn ngữ, gồm ranking, điểm thành phần, `metrics.json`, `manifest.json` và báo cáo đối chiếu paper |
| [`bge_m3/results_mupler/`](../bge_m3/results_mupler/) | Bảng kết quả, metrics và manifest của lượt MuPLeR |
| [`bge_m3/hybrid_weight_sensitivity.py`](../bge_m3/hybrid_weight_sensitivity.py), [`bge_m3/results_hybrid_sensitivity/`](../bge_m3/results_hybrid_sensitivity/) | Script phân tích độ nhạy α trên test tiếng Pháp, bảng CSV và biểu đồ nDCG@10 của MLDR và MuPLeR |
| [`mgte/results/`](../mgte/results/), [`mgte/results_mupler/`](../mgte/results_mupler/) | Bảng kết quả, metrics dạng hàng, metadata, trọng số hybrid và run test theo từng ngôn ngữ |
| [`loadDF_and_gradeYpred.ipynb`](../loadDF_and_gradeYpred.ipynb) | Đọc dữ liệu MLDR bằng Polars và chấm ranking dựa trên qrels |
| [`bge_m3/tests/`](../bge_m3/tests/), [`mgte/tests/`](../mgte/tests/) | Test dữ liệu, encode, scoring và evaluator. BGE-M3 có test parity tùy chọn với FlagEmbedding. mGTE có test stage, resume, rerank và chuyển đổi MuPLeR |

Chạy `python -m unittest discover -s tests -v` từ thư mục `bge_m3/` trong môi trường BGE-M3. Với mGTE, chạy `python -m pytest mgte/tests` từ gốc repo trong môi trường có cài [`requirements-dev.txt`](../mgte/requirements-dev.txt). Các bước thiết lập kiểm thử parity có trong README BGE-M3.

Các file trong `src/`, `notebooks/`, `configs/experiment.yaml` và `requirements.txt` ở gốc repo hiện là file khung. Mã BM25 và kết quả thí nghiệm giới hạn ngữ cảnh chưa được điền vào các notebook tương ứng. Các bảng trong tài liệu này lấy từ run đã lưu, với kết luận giới hạn ở ba ngôn ngữ MLDR và 14 ngôn ngữ MuPLeR đã đánh giá.
