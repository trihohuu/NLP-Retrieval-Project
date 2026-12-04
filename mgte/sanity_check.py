"""Cổng kiểm tra trước khi chạy lớn: load đủ head và tái tạo số trên model card / helper."""
import json
import sys
from pathlib import Path

import numpy as np

from mgte.config import Config
from mgte.meta import env_meta
from mgte.sparse import sparse_scores

_Q_EN = "what is the capital of China?"
_Q_ZH = "中国的首都在哪儿"
_DOCS = ["how to implement quick sort in python?", "北京", "快排算法介绍"]
_PAIRS = [
    ("中国的首都在哪儿", "北京"),
    ("what is the capital of China?", "北京"),
    ("how to implement quick sort in python?", "Introduction of quick sort"),
]


def _check(name: str, expected: list[float], got, tol: float) -> dict:
    got = [round(float(g), 4) for g in got]
    ok = len(got) == len(expected) and all(abs(g - e) <= tol for g, e in zip(got, expected))
    return {"name": name, "expected": expected, "got": got, "tol": tol, "ok": ok}


def run_sanity(cfg: Config) -> dict:
    from mgte.model import CrossEncoderReranker, TRMEncoder  # cần torch; lỗi load head sẽ raise

    encoder = TRMEncoder(cfg)
    reranker = CrossEncoderReranker(cfg)

    d_en, _ = encoder.encode([_Q_EN] + _DOCS)
    d_zh, s_zh = encoder.encode([_Q_ZH, _Q_EN] + _DOCS)
    checks = [
        _check("dense_en (model card)", [0.3017, 0.7504, 0.3203], d_en[1:] @ d_en[0], 0.01),
        _check("dense_zh (helper)", [0.8530, 0.2576, 0.7695, 0.3254], d_zh[1:] @ d_zh[0], 0.01),
        _check("sparse_zh (helper)", [0.0, 0.0, 4.6009, 1.5703], sparse_scores(s_zh[:1], s_zh[1:])[0], 0.05),
        _check("reranker (model card)", [1.2315, 0.5923, 0.3041], reranker.score(_PAIRS), 0.02),
    ]
    return {"passed": all(c["ok"] for c in checks), "checks": checks, "meta": env_meta(cfg)}


if __name__ == "__main__":
    result = run_sanity(Config(data_dir=Path("."), work_dir=Path(".")))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(0 if result["passed"] else 1)
