"""Encode BGE-M3 queries and build a resumable, language-specific corpus cache."""

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
from importlib.metadata import distribution, version
from itertools import islice
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from filelock import FileLock

from data import iter_docs

MODEL_ID = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
QUERY_MAX_LENGTH = 512
DOCUMENT_MAX_LENGTH = 8192
OUTPUT_FILES = ("docids.json", "dense.npy", "lexical.jsonl")


def download_checkpoint(cache_dir: Path) -> Path:
    """Return the pinned Hugging Face snapshot directory."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        allow_patterns=["*.json", "*.model", "*.pt", "pytorch_model.bin"],
        ignore_patterns=["onnx/*"],
    ))


def _device() -> str:
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _versions() -> dict[str, str]:
    versions = {
        name: version(name)
        for name in ("FlagEmbedding", "torch", "transformers", "numpy", "pyserini")
    }
    origin = distribution("FlagEmbedding").read_text("direct_url.json")
    if origin:
        commit = json.loads(origin).get("vcs_info", {}).get("commit_id")
        if commit:
            versions["FlagEmbedding_commit"] = commit
    return versions


def _load_model(checkpoint: Path, *, device: str, fp16: bool):
    from FlagEmbedding import BGEM3FlagModel

    return BGEM3FlagModel(
        str(checkpoint),
        pooling_method="cls",
        normalize_embeddings=True,
        query_instruction_for_retrieval=None,
        devices=device,
        use_fp16=fp16,
    )


def encode_rows(rows, *, model, max_length: int, batch_size: int,
                return_dense: bool, return_sparse: bool):
    """Yield (ID, dense float32 vector or None, lexical weights or None)."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    row_iter = iter(rows)
    while batch := list(islice(row_iter, batch_size)):
        result = model.encode(
            [text for _, text in batch],
            max_length=max_length,
            batch_size=batch_size,
            return_dense=return_dense,
            return_sparse=return_sparse,
            return_colbert_vecs=False,
        )
        dense = (
            np.asarray(result["dense_vecs"], dtype=np.float32)
            if return_dense
            else [None] * len(batch)
        )
        sparse = result["lexical_weights"] if return_sparse else [None] * len(batch)
        for (row_id, _), vector, weights in zip(batch, dense, sparse, strict=True):
            if weights is not None:
                weights = {token: float(value) for token, value in weights.items()}
            yield row_id, vector, weights


def encode_queries(rows, *, checkpoint: Path, query_batch_size: int):
    """Encode dense queries in FP32 and sparse queries in FP16 on CUDA."""
    rows = list(rows)
    if not rows:
        return
    device = _device()
    options = {"max_length": QUERY_MAX_LENGTH, "batch_size": query_batch_size}
    model = _load_model(checkpoint, device=device, fp16=False)
    dense = list(encode_rows(rows, model=model, return_dense=True, return_sparse=False, **options))
    del model
    model = _load_model(checkpoint, device=device, fp16=device.startswith("cuda"))
    for (qid, vector, _), (_, _, weights) in zip(
        dense,
        encode_rows(rows, model=model, return_dense=False, return_sparse=True, **options),
        strict=True,
    ):
        yield qid, vector, weights


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_shard(path: Path, rows) -> None:
    ids, vectors, weights = zip(*rows)
    dense = io.BytesIO()
    np.save(dense, np.stack(vectors), allow_pickle=False)
    payload = {
        "docids.json": _json_bytes(ids),
        "dense.npy": dense.getvalue(),
        "lexical.jsonl": b"".join(
            _json_bytes({"docid": docid, "lexical_weights": terms}) + b"\n"
            for docid, terms in zip(ids, weights, strict=True)
        ),
    }
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with ZipFile(staged, "w") as archive:
            for name, content in payload.items():
                archive.writestr(name, content)
            archive.writestr("checksums.json", _json_bytes({
                name: hashlib.sha256(content).hexdigest() for name, content in payload.items()
            }))
        os.replace(staged, path)


def _read_shard(path: Path, expected_ids: list[str]):
    try:
        with ZipFile(path) as archive:
            checksums = json.loads(archive.read("checksums.json"))
            payload = {name: archive.read(name) for name in OUTPUT_FILES}
        if checksums != {
            name: hashlib.sha256(content).hexdigest() for name, content in payload.items()
        }:
            return None
        ids = json.loads(payload["docids.json"])
        dense = np.load(io.BytesIO(payload["dense.npy"]), allow_pickle=False)
        lexical = payload["lexical.jsonl"]
        if (
            ids == expected_ids
            and dense.ndim == 2
            and dense.shape[0] == len(ids)
            and dense.dtype == np.float32
            and [json.loads(line)["docid"] for line in lexical.splitlines()] == ids
        ):
            return dense, lexical
    except (OSError, BadZipFile, KeyError, ValueError, TypeError, EOFError):
        return None
    return None


def _publish_cache(cache: Path, config: dict, ids: list[str], parts: list, shards: dict) -> None:
    manifest = cache / "manifest.json"
    manifest.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        stage = Path(temp)
        (stage / "docids.json").write_bytes(_json_bytes(ids))
        np.save(stage / "dense.npy", np.concatenate([dense for dense, _ in parts]), allow_pickle=False)
        with (stage / "lexical.jsonl").open("wb") as output:
            for _, lexical in parts:
                output.write(lexical)
        (stage / manifest.name).write_bytes(_json_bytes({
            "config": config, "documents": len(ids), "shards": shards,
            "files": {name: _file_hash(stage / name) for name in OUTPUT_FILES},
        }))
        for name in (*OUTPUT_FILES, manifest.name):
            os.replace(stage / name, cache / name)


def _cache_is_complete(cache: Path, config: dict, shards: dict) -> bool:
    try:
        manifest = json.loads((cache / "manifest.json").read_bytes())
        return (
            manifest["config"] == config
            and manifest["shards"] == shards
            and manifest["files"] == {name: _file_hash(cache / name) for name in OUTPUT_FILES}
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def build_cache(root: Path, lang: str, checkpoint: Path, out: Path, *,
                document_batch_size: int, shard_size: int = 128,
                document_max_length: int | None = None, profile: dict | None = None) -> Path:
    """Resume a corpus cache. Readers use only caches with a completed manifest."""
    if min(document_batch_size, shard_size) < 1:
        raise ValueError("document_batch_size and shard_size must be positive")
    if not re.fullmatch(r"[0-9a-f]{40}", checkpoint.name):
        raise ValueError("checkpoint must be an immutable snapshot path ending in its revision SHA")
    device = _device()
    fp16 = device.startswith("cuda")
    max_length = DOCUMENT_MAX_LENGTH if document_max_length is None else document_max_length
    if max_length < 1:
        raise ValueError("document_max_length must be positive")
    config = {
        "format": 1,
        "corpus_sha256": _file_hash(root / "corpus.jsonl"),
        "language": lang, "revision": checkpoint.name,
        "max_length": max_length, "pooling": "cls", "normalize": True,
        "precision": "fp16" if fp16 else "fp32", "device_type": device.split(":")[0],
        "shard_size": shard_size, "versions": _versions(),
    }
    cache = out / hashlib.sha256(_json_bytes(config)).hexdigest()
    shard_dir = cache / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / "build.lock"):
        rows = iter_docs(root, lang)
        all_ids, parts, shard_hashes = [], [], {}
        model = None
        for number, batch in enumerate(iter(lambda: list(islice(rows, shard_size)), [])):
            ids = [docid for docid, _ in batch]
            path = shard_dir / f"{number:06d}.zip"
            part = _read_shard(path, ids)
            if part is None:
                (cache / "manifest.json").unlink(missing_ok=True)
                if model is None:
                    model = _load_model(checkpoint, device=device, fp16=fp16)
                    if profile is not None:
                        _warm_up(model, batch[0], device, max_length)
                options = dict(model=model, max_length=max_length,
                               batch_size=document_batch_size, return_dense=True, return_sparse=True)
                encoded = (_profile_batch(batch, options, device, profile) if profile is not None
                           else list(encode_rows(batch, **options)))
                _write_shard(path, encoded)
                part = _read_shard(path, ids)
                if part is None:
                    raise ValueError(f"Invalid encoded shard: {path}")
            all_ids.extend(ids)
            parts.append(part)
            shard_hashes[path.name] = _file_hash(path)
        if not parts:
            raise ValueError(f"No documents found for {lang}")
        if not _cache_is_complete(cache, config, shard_hashes):
            _publish_cache(cache, config, all_ids, parts, shard_hashes)
    return cache


def _warm_up(model, row, device: str, max_length: int) -> None:
    import torch

    list(encode_rows([row], model=model, max_length=max_length, batch_size=1,
                     return_dense=True, return_sparse=True))
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _profile_batch(batch, options, device: str, profile: dict):
    from time import perf_counter

    import torch

    gpu = device.startswith("cuda")
    if gpu:
        torch.cuda.synchronize(device)
    start = perf_counter()
    encoded = list(encode_rows(batch, **options))
    if gpu:
        torch.cuda.synchronize(device)
        profile.update(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            gpu=torch.cuda.get_device_name(device),
        )
    profile["encode_seconds"] = profile.get("encode_seconds", 0.0) + perf_counter() - start
    profile["encoded_documents"] = profile.get("encoded_documents", 0) + len(batch)
    return encoded


def check_dense_query_parity(checkpoint: Path) -> dict:
    """Compare a short FP32 query with the original MLDR query encoder."""
    import torch
    from pyserini.encode import AutoQueryEncoder

    device = _device()
    query = "भारत की राजधानी क्या है?"
    reference = AutoQueryEncoder(encoder_dir=str(checkpoint), device=device, pooling="cls", l2_norm=True)
    reference_dtype = next(reference.model.parameters()).dtype
    tokens = len(reference.tokenizer(query)["input_ids"])
    expected = reference.encode(query)
    del reference
    model = _load_model(checkpoint, device=device, fp16=False)
    _, actual, _ = next(encode_rows(
        [("probe", query)], model=model, max_length=QUERY_MAX_LENGTH,
        batch_size=1, return_dense=True, return_sparse=False,
    ))
    actual_dtype = next(model.model.parameters()).dtype
    if reference_dtype != torch.float32 or actual_dtype != torch.float32 or tokens >= QUERY_MAX_LENGTH:
        raise ValueError(f"Unexpected parity inputs: {reference_dtype}, {actual_dtype}, {tokens} tokens")
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    return {
        "device": device, "tokens": tokens, "reference_dtype": str(reference_dtype),
        "actual_dtype": str(actual_dtype), "max_absolute_error": float(np.max(np.abs(actual - expected))),
        "revision": checkpoint.name, "versions": _versions(),
    }


def check_sparse_score_parity(checkpoint: Path) -> dict:
    """Compare sparse scoring with FlagEmbedding on actual lexical weights."""
    from search import sparse_score

    device = _device()
    model = _load_model(checkpoint, device=device, fp16=device.startswith("cuda"))
    encoded = list(encode_rows(
        [("q", "भारत की राजधानी"), ("d", "भारत की राजधानी नई दिल्ली है।")],
        model=model, max_length=QUERY_MAX_LENGTH, batch_size=2,
        return_dense=False, return_sparse=True,
    ))
    query, document = encoded[0][2], encoded[1][2]
    expected = model.compute_lexical_matching_score(query, document)
    actual = sparse_score(query, document)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)
    return {"reference_score": float(expected), "score": float(actual)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-cache", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--check-dense-query", action="store_true")
    args = parser.parse_args()
    snapshot = download_checkpoint(args.checkpoint_cache)
    print(snapshot)
    if args.check_dense_query:
        print(json.dumps(check_dense_query_parity(snapshot), indent=2))
