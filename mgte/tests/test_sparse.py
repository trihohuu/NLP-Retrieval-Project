import numpy as np

from mgte.sparse import build_id_keys, build_id_to_str, quantize, skip_ids_of, sparse_scores, token_weights_to_dict


def test_token_weights_max_and_skip():
    id_to_str = ["<s>", "a", "b", "a", "</s>"]
    out = token_weights_to_dict(
        weights=[9, 0.5, 0.0, 0.8, 9],
        input_ids=[0, 1, 2, 3, 4],
        id_to_str=id_to_str,
        skip_ids={0, 4},
    )
    # id 1 và 3 cùng decode thành "a" -> lấy max; "b" có trọng số 0 nên bị bỏ.
    assert out == {"a": 0.8}


def test_sparse_scores_matches_bruteforce():
    q = [{"a": 1.0, "b": 2.0}]
    d = [{"a": 3.0}, {"b": 0.5, "c": 9.0}, {}]
    s = sparse_scores(q, d)
    assert s.dtype == np.float32
    np.testing.assert_allclose(s, [[3.0, 1.0, 0.0]])


def test_sparse_scores_empty_vectors():
    s = sparse_scores([{}], [{}, {"a": 1.0}])
    assert s.shape == (1, 2)
    assert s.dtype == np.float32
    np.testing.assert_allclose(s, [[0.0, 0.0]])


def test_sparse_scores_all_empty_lists():
    s = sparse_scores([{}, {}], [{}, {}, {}])
    assert s.shape == (2, 3)
    assert not s.any()


class _FakeTok:
    cls_token_id = 0
    eos_token_id = 4
    pad_token_id = 1
    unk_token_id = None
    _vocab = ["<s>", "<pad>", "x", "y", "</s>"]

    def __len__(self):
        return len(self._vocab)

    def decode(self, ids):
        return "".join(self._vocab[i] for i in ids)


def test_tokenizer_helpers_with_fake_tokenizer():
    tok = _FakeTok()
    assert build_id_to_str(tok) == ["<s>", "<pad>", "x", "y", "</s>"]
    assert skip_ids_of(tok) == {0, 1, 4}


def test_quantize_ceil_values():
    out = quantize([{"a": 0.5, "b": 0.0123, "c": 1e-6, "d": 2.0}, {}])
    assert out == [{"a": 50.0, "b": 2.0, "c": 1.0, "d": 200.0}, {}]


def test_quantize_does_not_mutate_input():
    vecs = [{"a": 0.5}]
    quantize(vecs)
    assert vecs == [{"a": 0.5}]


def test_quantize_then_scores_are_integer_dot():
    q = quantize([{"a": 0.011, "b": 0.5}])               # a->2, b->50
    d = quantize([{"a": 0.02}, {"b": 0.031, "x": 1.0}])  # a->2 ; b->4
    np.testing.assert_allclose(sparse_scores(q, d), [[4.0, 200.0]])


def test_token_weights_by_id_keys():
    out = token_weights_to_dict(
        weights=[9, 0.5, 0.0, 0.8, 0.3, 9],
        input_ids=[0, 1, 2, 3, 1, 4],
        id_to_str=build_id_keys(5),
        skip_ids={0, 4},
    )
    # id 1 xuất hiện 2 lần -> max 0.5; id 3 tách riêng dù decode có thể trùng chuỗi; id 2 trọng số 0 bị bỏ
    assert out == {"1": 0.5, "3": 0.8}
