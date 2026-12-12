from dataclasses import dataclass
from pathlib import Path

LEGACY_BASE_REVISION = "9bbca17"
LEGACY_RERANKER_REVISION = "8215cf0"

# Table 18 của paper mGTE, MLDR nDCG@10.
PAPER_NDCG10: dict[str, dict[str, float]] = {
    "dense": {"fr": 76.2, "hi": 45.2, "ko": 46.7},
    "sparse": {"fr": 88.4, "hi": 61.0, "ko": 64.2},
    "hybrid": {"fr": 88.6, "hi": 61.6, "ko": 64.6},
    "sparse_q": {"fr": 88.4, "hi": 61.0, "ko": 64.2},  # cùng số paper với sparse
    "hybrid_q": {"fr": 88.6, "hi": 61.6, "ko": 64.6},  # cùng số paper với hybrid
    "sparse_id": {"fr": 88.4, "hi": 61.0, "ko": 64.2},  # cùng số paper với sparse
    "hybrid_id": {"fr": 88.6, "hi": 61.6, "ko": 64.6},  # cùng số paper với hybrid
    "rerank": {"fr": 89.6, "hi": 67.8, "ko": 71.1},
    "rerank_id": {"fr": 89.6, "hi": 67.8, "ko": 71.1},  # cùng số paper với rerank
}


# w cố định cho hybrid_id khi chạy --no-dev (MuPLeR không có dev). Bằng w chọn trên dev MLDR,
# xem mgte/results/w_selection_id.json (cả fr/hi/ko đều 0.001); test_mldr_hybrid_id_w_matches_results giữ hai nơi khớp nhau.
MLDR_HYBRID_ID_W = 0.001


@dataclass(frozen=True)
class Config:
    data_dir: Path
    work_dir: Path
    languages: tuple[str, ...] = ("fr", "hi", "ko")
    base_model: str = "Alibaba-NLP/gte-multilingual-base"
    base_revision: str = "6dde5e2ebcac02a5459a3cf310346901fa1dc8ff"
    reranker_model: str = "Alibaba-NLP/gte-multilingual-reranker-base"
    reranker_revision: str = "9ba3cad4568fc0c9299265c963d1eb11df23840d"
    legacy_remote_code: bool = False
    max_length: int = 8192
    top_k: int = 100
    w_grid: tuple[float, ...] = (0.001, 0.002, 0.003, 0.005, 0.007, 0.01)
    w_grid_extended: tuple[float, ...] = (0.0003, 0.0005, 0.02, 0.03)
    encode_chunk_size: int = 256
    rerank_chunk_queries: int = 10
    max_batch_tokens: int = 16384
    no_dev: bool = False  # data không có dev.jsonl (MuPLeR): chỉ test, hybrid_id dùng w cố định

    @property
    def qrels_dir(self) -> Path:
        return self.data_dir / "qrels"
