"""Meta môi trường cho run file / bảng kết quả. Không import torch ở module level."""
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

from mgte.config import LEGACY_BASE_REVISION, LEGACY_RERANKER_REVISION, Config


def model_sources(cfg: Config) -> dict[str, tuple[str, str, bool]]:
    """(name, revision, trust_remote_code) thực sự được load; dùng chung cho load model và env_meta."""
    if cfg.legacy_remote_code:
        return {
            "base": (cfg.base_model, LEGACY_BASE_REVISION, True),
            "reranker": (cfg.reranker_model, LEGACY_RERANKER_REVISION, True),
        }
    return {
        "base": (cfg.base_model, cfg.base_revision, False),
        "reranker": (cfg.reranker_model, cfg.reranker_revision, False),
    }


def _version(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def _gpu() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(0)


def env_meta(cfg: Config) -> dict:
    src = model_sources(cfg)
    return {
        "base_model": src["base"][0],
        "base_revision": src["base"][1],
        "reranker_model": src["reranker"][0],
        "reranker_revision": src["reranker"][1],
        "legacy_remote_code": cfg.legacy_remote_code,
        "transformers": _version("transformers"),
        "torch": _version("torch"),
        "gpu": _gpu(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
