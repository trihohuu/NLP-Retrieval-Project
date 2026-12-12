| variant | fr | hi | ko |
|---|---|---|---|
| dense | 76.2 (paper 76.2, -0.0) | 45.1 (paper 45.2, -0.1) | 46.7 (paper 46.7, +0.0) |
| sparse | 87.7 (paper 88.4, -0.7) | 59.7 (paper 61.0, -1.3) | 61.6 (paper 64.2, -2.6) |
| hybrid | 83.5 (paper 88.6, -5.1) | 54.3 (paper 61.6, -7.3) | 57.7 (paper 64.6, -6.9) |
| sparse_q | 87.8 (paper 88.4, -0.6) | 59.7 (paper 61.0, -1.3) | 61.8 (paper 64.2, -2.4) |
| hybrid_q | 87.8 (paper 88.6, -0.8) | 59.5 (paper 61.6, -2.1) | 62.0 (paper 64.6, -2.6) |
| sparse_id | 88.4 (paper 88.4, -0.0) | 61.0 (paper 61.0, -0.0) | 64.3 (paper 64.2, +0.1) |
| hybrid_id | 88.4 (paper 88.6, -0.2) | 61.0 (paper 61.6, -0.6) | 64.3 (paper 64.6, -0.3) |
| rerank | 90.2 (paper 89.6, +0.6) | 69.3 (paper 67.8, +1.5) | 74.8 (paper 71.1, +3.7) |
| rerank_id | 91.1 (paper 89.6, +1.5) | 70.7 (paper 67.8, +2.9) | 76.8 (paper 71.1, +5.7) |

## Meta

- base_model: Alibaba-NLP/gte-multilingual-base
- base_revision: 6dde5e2ebcac02a5459a3cf310346901fa1dc8ff
- reranker_model: Alibaba-NLP/gte-multilingual-reranker-base
- reranker_revision: 9ba3cad4568fc0c9299265c963d1eb11df23840d
- legacy_remote_code: False
- transformers: 5.18.0
- torch: 2.11.0+cu130
- gpu: Tesla T4
- created_at: 2026-12-10T16:01:14.559949+00:00
- encode_meta: {'fr': {'base_model': 'Alibaba-NLP/gte-multilingual-base', 'base_revision': '6dde5e2ebcac02a5459a3cf310346901fa1dc8ff', 'reranker_model': 'Alibaba-NLP/gte-multilingual-reranker-base', 'reranker_revision': '9ba3cad4568fc0c9299265c963d1eb11df23840d', 'legacy_remote_code': False, 'transformers': '5.18.0', 'torch': '2.11.0+cu130', 'gpu': 'Tesla T4', 'created_at': '2026-12-10T05:38:14.378323+00:00'}, 'hi': {'base_model': 'Alibaba-NLP/gte-multilingual-base', 'base_revision': '6dde5e2ebcac02a5459a3cf310346901fa1dc8ff', 'reranker_model': 'Alibaba-NLP/gte-multilingual-reranker-base', 'reranker_revision': '9ba3cad4568fc0c9299265c963d1eb11df23840d', 'legacy_remote_code': False, 'transformers': '5.18.0', 'torch': '2.11.0+cu130', 'gpu': 'Tesla T4', 'created_at': '2026-12-10T05:51:35.540568+00:00'}, 'ko': {'base_model': 'Alibaba-NLP/gte-multilingual-base', 'base_revision': '6dde5e2ebcac02a5459a3cf310346901fa1dc8ff', 'reranker_model': 'Alibaba-NLP/gte-multilingual-reranker-base', 'reranker_revision': '9ba3cad4568fc0c9299265c963d1eb11df23840d', 'legacy_remote_code': False, 'transformers': '5.18.0', 'torch': '2.11.0+cu130', 'gpu': 'Tesla T4', 'created_at': '2026-12-10T06:18:34.297251+00:00'}}
