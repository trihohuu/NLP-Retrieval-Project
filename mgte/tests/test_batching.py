import pytest

from mgte.batching import assert_heads_loaded, length_sorted_batches, tokenize_pairs, tokenize_texts


class FakeTokenizer:
    """Ghi lại args/kwargs của lần gọi cuối, trả input_ids giả (mỗi text một id)."""

    def __init__(self):
        self.args = None
        self.kwargs = None

    def __call__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        return {"input_ids": [[0, i + 5, 2] for i in range(len(args[0]))]}


def test_tokenize_texts_passes_max_length():
    tok = FakeTokenizer()
    ids = tokenize_texts(tok, ["x"], 8192)
    assert tok.kwargs["max_length"] == 8192
    assert tok.kwargs["truncation"] is True
    assert tok.kwargs["padding"] is False
    assert tok.args == (["x"],)
    assert ids == [[0, 5, 2]]


def test_tokenize_pairs_passes_max_length():
    tok = FakeTokenizer()
    ids = tokenize_pairs(tok, [("q1", "d1"), ("q2", "d2")], 8192)
    assert tok.kwargs["max_length"] == 8192
    assert tok.kwargs["truncation"] is True
    assert tok.kwargs["padding"] is False
    assert tok.args == (["q1", "q2"], ["d1", "d2"])
    assert ids == [[0, 5, 2], [0, 6, 2]]


def test_length_sorted_batches():
    batches = length_sorted_batches([10, 8000, 300, 8192], 16384)
    assert batches == [[3, 1], [2, 0]]
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3]


def test_length_sorted_batches_oversize_single():
    assert length_sorted_batches([9000], 4096) == [[0]]


def test_assert_heads_loaded():
    info = {"missing_keys": ["classifier.weight"], "unexpected_keys": [], "mismatched_keys": []}
    with pytest.raises(RuntimeError, match="classifier.weight"):
        assert_heads_loaded(info, "some/model")
    assert_heads_loaded({"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []}, "some/model")
    assert_heads_loaded({}, "some/model")
