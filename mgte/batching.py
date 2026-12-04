"""Phần thuần Python của model wrapper (không import torch) để test được ở local."""


def tokenize_texts(tokenizer, texts: list[str], max_length: int) -> list[list[int]]:
    enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    return enc["input_ids"]


def tokenize_pairs(tokenizer, pairs: list[tuple[str, str]], max_length: int) -> list[list[int]]:
    enc = tokenizer(
        [q for q, _ in pairs], [d for _, d in pairs], truncation=True, max_length=max_length, padding=False
    )
    return enc["input_ids"]


def length_sorted_batches(lengths: list[int], max_batch_tokens: int) -> list[list[int]]:
    """Index sắp theo độ dài giảm dần (stable), gom tham lam: len(batch) * max_len <= max_batch_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    batches: list[list[int]] = []
    batch: list[int] = []
    max_len = 0
    for i in order:
        if batch and (len(batch) + 1) * max_len <= max_batch_tokens:
            batch.append(i)
            continue
        if batch:
            batches.append(batch)
        batch, max_len = [i], lengths[i]  # phần tử đầu là dài nhất của batch
    if batch:
        batches.append(batch)
    return batches


def assert_heads_loaded(loading_info: dict, name: str) -> None:
    """Head thiếu/thừa key sẽ bị khởi tạo ngẫu nhiên mà không báo lỗi -> raise thật to."""
    bad = {k: loading_info.get(k) or [] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        details = "; ".join(f"{k}={list(v)}" for k, v in bad.items())
        raise RuntimeError(f"{name}: head/weights do not match checkpoint: {details}")
