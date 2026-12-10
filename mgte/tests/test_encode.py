import numpy as np
import pytest

from mgte.encode import encode_collection, load_encoded

DIM = 4


class CountingEncoder:
    """Encoder giả: dense L2-normalized float32 xác định theo text, sparse {text: 1.0}; đếm số text nhận được."""

    def __init__(self):
        self.n_texts = 0
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        self.n_texts += len(texts)
        dense = np.zeros((len(texts), DIM), dtype=np.float32)
        for k, t in enumerate(texts):
            v = np.array([(sum(map(ord, t)) + j + 1) % 7 + 1 for j in range(DIM)], dtype=np.float32)
            dense[k] = v / np.linalg.norm(v)
        return dense, [{t: 1.0} for t in texts], [{f"#{t}": 2.0} for t in texts]


def _data(n):
    return [f"doc-fr-{i}" for i in range(n)], [f"text {i}" for i in range(n)]


def test_encode_roundtrip(tmp_path):
    ids, texts = _data(5)
    enc = CountingEncoder()
    encode_collection(ids, texts, enc, tmp_path, chunk_size=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "chunk_00000.npz", "chunk_00001.npz", "chunk_00002.npz"
    ]
    out_ids, dense, sparse, sparse_id = load_encoded(tmp_path)
    assert out_ids == ids
    assert dense.shape == (5, DIM)
    assert dense.dtype == np.float32
    assert sparse == [{t: 1.0} for t in texts]
    assert sparse_id == [{f"#{t}": 2.0} for t in texts]
    expected, _, _ = CountingEncoder().encode(texts)
    np.testing.assert_allclose(dense, expected, atol=1e-3)


def test_resume_skips_done_chunks(tmp_path):
    ids, texts = _data(5)
    enc = CountingEncoder()
    encode_collection(ids, texts, enc, tmp_path, chunk_size=2)
    assert enc.n_texts == 5
    enc2 = CountingEncoder()
    encode_collection(ids, texts, enc2, tmp_path, chunk_size=2)
    assert enc2.n_texts == 0
    assert enc2.calls == 0


def test_resume_ignores_tmp_and_mismatched_chunks(tmp_path):
    ids, texts = _data(6)
    encode_collection(ids, texts, CountingEncoder(), tmp_path, chunk_size=2)
    (tmp_path / "chunk_00002.npz").unlink()
    (tmp_path / "chunk_00002.npz.tmp").write_bytes(b"garbage")
    np.savez(
        tmp_path / "chunk_00000.npz",
        ids=np.array(["other-0", "other-1"], dtype=str),
        dense=np.zeros((2, DIM), dtype=np.float16),
        sparse_json=np.array("[{}, {}]"),
        sparse_id_json=np.array("[{}, {}]"),
    )
    enc = CountingEncoder()
    encode_collection(ids, texts, enc, tmp_path, chunk_size=2)
    assert enc.n_texts == 4
    assert enc.calls == 2
    out_ids, dense, _, _ = load_encoded(tmp_path)
    assert out_ids == ids
    assert dense.shape == (6, DIM)


def test_corrupt_chunk_is_reencoded(tmp_path):
    ids, texts = _data(4)
    encode_collection(ids, texts, CountingEncoder(), tmp_path, chunk_size=2)
    (tmp_path / "chunk_00001.npz").write_bytes(b"not a zip")
    enc = CountingEncoder()
    encode_collection(ids, texts, enc, tmp_path, chunk_size=2)
    assert enc.n_texts == 2
    assert load_encoded(tmp_path)[0] == ids


def test_stale_chunks_removed_when_chunk_size_changes(tmp_path):
    ids, texts = _data(6)
    encode_collection(ids, texts, CountingEncoder(), tmp_path, chunk_size=2)  # 3 chunk
    encode_collection(ids, texts, CountingEncoder(), tmp_path, chunk_size=3)  # 2 chunk
    assert sorted(p.name for p in tmp_path.glob("chunk_*.npz")) == ["chunk_00000.npz", "chunk_00001.npz"]
    out_ids, dense, _, _ = load_encoded(tmp_path)
    assert out_ids == ids
    assert dense.shape == (6, DIM)


def test_chunk_without_sparse_id_is_reencoded(tmp_path):
    ids, texts = _data(2)
    with open(tmp_path / "chunk_00000.npz", "wb") as f:  # chunk kiểu cũ (trước spec 5.6c)
        np.savez_compressed(f, ids=np.array(ids, dtype=str),
                            dense=np.zeros((2, DIM), dtype=np.float16), sparse_json=np.array("[{}, {}]"))
    enc = CountingEncoder()
    encode_collection(ids, texts, enc, tmp_path, chunk_size=2)
    assert enc.n_texts == 2
    assert load_encoded(tmp_path)[3] == [{f"#{t}": 2.0} for t in texts]


def test_load_encoded_old_chunk_raises_clear_error(tmp_path):
    ids, _ = _data(2)
    with open(tmp_path / "chunk_00000.npz", "wb") as f:  # chunk kiểu cũ (trước spec 5.6c)
        np.savez_compressed(f, ids=np.array(ids, dtype=str),
                            dense=np.zeros((2, DIM), dtype=np.float16), sparse_json=np.array("[{}, {}]"))
    with pytest.raises(RuntimeError, match="sparse_id_json") as e:
        load_encoded(tmp_path)
    assert "chunk_00000.npz" in str(e.value)
