import importlib.util
from datetime import datetime

import pytest

from mgte.config import LEGACY_BASE_REVISION, LEGACY_RERANKER_REVISION, Config
from mgte.meta import env_meta

META_KEYS = {
    "base_model", "base_revision", "reranker_model", "reranker_revision",
    "legacy_remote_code", "transformers", "torch", "gpu", "created_at",
}


def test_env_meta_without_torch(tmp_path):
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("test này dành cho máy không có torch")
    cfg = Config(tmp_path, tmp_path)
    meta = env_meta(cfg)
    assert set(meta) == META_KEYS
    assert meta["base_model"] == cfg.base_model
    assert meta["base_revision"] == cfg.base_revision
    assert meta["reranker_revision"] == cfg.reranker_revision
    assert meta["legacy_remote_code"] is False
    assert meta["torch"] is None
    assert meta["gpu"] is None
    datetime.fromisoformat(meta["created_at"])

    legacy = env_meta(Config(tmp_path, tmp_path, legacy_remote_code=True))
    assert legacy["base_revision"] == LEGACY_BASE_REVISION
    assert legacy["reranker_revision"] == LEGACY_RERANKER_REVISION
    assert legacy["legacy_remote_code"] is True


def test_model_module_imports():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import mgte.model  # noqa: F401
