import json
import os
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from mgte.sparse import SparseVec


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> tuple[np.ndarray, list[SparseVec], list[SparseVec]]:
        """Trả về (dense float32 [n, dim] đã normalize, sparse khóa theo chuỗi decode, sparse khóa theo id token), mỗi list dài n."""
        ...


def _chunk_path(out_dir: Path, i: int) -> Path:
    return out_dir / f"chunk_{i:05d}.npz"


def _chunk_done(path: Path, expected_ids: list[str]) -> bool:
    """True nếu file đọc được, ids khớp đúng thứ tự và có sparse_id_json; file hỏng hoặc chunk cũ (trước spec 5.6c) coi như không khớp."""
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            return z["ids"].tolist() == expected_ids and "sparse_id_json" in z.files
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def _write_chunk(path: Path, ids: list[str], dense: np.ndarray, sparse: list[SparseVec], sparse_id: list[SparseVec]
) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:  # mở file tự tay: np.savez_compressed(path) sẽ tự thêm ".npz" vào đường dẫn
        np.savez_compressed(
            f,
            ids=np.array(ids, dtype=str),
            dense=dense.astype(np.float16),
            sparse_json=np.array(json.dumps(sparse)),
            sparse_id_json=np.array(json.dumps(sparse_id)),
        )
    os.replace(tmp, path)


def encode_collection(
    ids: list[str], texts: list[str], encoder: Encoder, out_dir: Path, chunk_size: int
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(ids) + chunk_size - 1) // chunk_size
    for i in range(n_chunks):
        sl = slice(i * chunk_size, (i + 1) * chunk_size)
        path = _chunk_path(out_dir, i)
        if _chunk_done(path, ids[sl]):
            continue
        dense, sparse, sparse_id = encoder.encode(texts[sl])
        _write_chunk(path, ids[sl], dense, sparse, sparse_id)
        print(f"{datetime.now().isoformat(timespec='seconds')} {out_dir} chunk {i + 1}/{n_chunks}: {len(ids[sl])} items", flush=True)
    # chunk cũ từ lần chạy với chunk_size/collection khác sẽ làm load_encoded trùng/thừa id
    for p in out_dir.glob("chunk_*.npz"):
        if int(re.fullmatch(r"chunk_(\d+)\.npz", p.name).group(1)) >= n_chunks:
            p.unlink()


def load_encoded(out_dir: Path) -> tuple[list[str], np.ndarray, list[SparseVec], list[SparseVec]]:
    ids: list[str] = []
    dense: list[np.ndarray] = []
    sparse: list[SparseVec] = []
    sparse_id: list[SparseVec] = []
    for p in sorted(Path(out_dir).glob("chunk_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            if "sparse_id_json" not in z.files:
                raise RuntimeError(
                    f"{p}: chunk thiếu 'sparse_id_json', cache này có trước spec 5.6c; "
                    "phải encode lại bằng --stage encode vào work dir mới"
                )
            ids.extend(z["ids"].tolist())
            dense.append(z["dense"].astype(np.float32))
            sparse.extend(json.loads(str(z["sparse_json"])))
            sparse_id.extend(json.loads(str(z["sparse_id_json"])))
    return ids, np.concatenate(dense, axis=0), sparse, sparse_id
