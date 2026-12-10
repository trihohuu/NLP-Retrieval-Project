import math
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix

SparseVec = dict[str, float]


def token_weights_to_dict(
    weights: Sequence[float],
    input_ids: Sequence[int],
    id_to_str: Sequence[str],
    skip_ids: set[int],
) -> SparseVec:
    """Như gte_embedding.py: bỏ special id và trọng số <= 0, gộp theo chuỗi token, lấy max."""
    out: SparseVec = {}
    for w, i in zip(weights, input_ids):
        i = int(i)
        w = float(w)
        if i in skip_ids or w <= 0:
            continue
        tok = id_to_str[i]
        if w > out.get(tok, 0.0):
            out[tok] = w
    return out


def build_id_to_str(tokenizer) -> list[str]:
    return [tokenizer.decode([i]) for i in range(len(tokenizer))]


def build_id_keys(n: int) -> list[str]:
    """Khóa theo id token (spec 5.6c): id i -> str(i), không qua decode nên không gộp các id cùng chuỗi."""
    return [str(i) for i in range(n)]


def skip_ids_of(tokenizer) -> set[int]:
    ids = (tokenizer.cls_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.unk_token_id)
    return {int(i) for i in ids if i is not None}


def quantize(vecs: list[SparseVec]) -> list[SparseVec]:
    """Lượng tử hóa trọng số sparse: w -> ceil(w * 100), trả list dict mới (không sửa đầu vào).

    Theo dòng comment trong gte_embedding.py và FlagEmbedding MLDR (int(np.ceil(value * 100))), spec 5.6b.
    Dùng ceil nên trọng số dương rất nhỏ (vd 1e-6) vẫn thành 1.0.
    """
    return [{tok: float(math.ceil(w * 100)) for tok, w in v.items()} for v in vecs]


def _to_csr(vecs: list[SparseVec], vocab: dict[str, int]) -> csr_matrix:
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for v in vecs:
        for tok, w in v.items():
            indices.append(vocab[tok])
            data.append(w)
        indptr.append(len(indices))
    return csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int64), np.asarray(indptr, dtype=np.int64)),
        shape=(len(vecs), max(len(vocab), 1)),
    )


def sparse_scores(q_vecs: list[SparseVec], d_vecs: list[SparseVec]) -> np.ndarray:
    """float32 [nq, nd] = sum over shared tokens of w_q * w_d."""
    vocab: dict[str, int] = {}
    for v in q_vecs:
        for tok in v:
            vocab.setdefault(tok, len(vocab))
    # Token chỉ có ở doc mà không có ở query không đóng góp điểm nên bỏ qua.
    d_filtered = [{t: w for t, w in v.items() if t in vocab} for v in d_vecs]
    q = _to_csr(q_vecs, vocab)
    d = _to_csr(d_filtered, vocab)
    return np.asarray((q @ d.T).todense(), dtype=np.float32)
