"""Phần duy nhất đụng torch/transformers: encoder TRM (dense + sparse) và cross-encoder reranker."""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

from mgte.batching import assert_heads_loaded, length_sorted_batches, tokenize_pairs, tokenize_texts
from mgte.config import Config
from mgte.meta import model_sources
from mgte.sparse import SparseVec, build_id_keys, build_id_to_str, skip_ids_of, token_weights_to_dict


def _load(auto_cls, name: str, revision: str, trust_remote_code: bool, device: str):
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=trust_remote_code)
    tokenizer.padding_side = "right"  # CLS ở vị trí 0, trọng số token khớp input_ids từ đầu hàng
    model, info = auto_cls.from_pretrained(
        name,
        revision=revision,
        trust_remote_code=trust_remote_code,
        dtype=torch.float16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert_heads_loaded(info, name)
    return tokenizer, model.to(device).eval()


class TRMEncoder:
    def __init__(self, cfg: Config, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        name, rev, trc = model_sources(cfg)["base"]
        self.tokenizer, self.model = _load(AutoModelForTokenClassification, name, rev, trc, device)
        self.id_to_str = build_id_to_str(self.tokenizer)
        self.id_keys = build_id_keys(len(self.tokenizer))
        self.skip_ids = skip_ids_of(self.tokenizer)

    def encode(self, texts: list[str]) -> tuple[np.ndarray, list[SparseVec], list[SparseVec]]:
        hidden = self.model.config.hidden_size
        if not texts:
            return np.zeros((0, hidden), dtype=np.float32), [], []
        ids = tokenize_texts(self.tokenizer, texts, self.cfg.max_length)
        dense = np.zeros((len(texts), hidden), dtype=np.float32)
        sparse: list[SparseVec | None] = [None] * len(texts)
        sparse_id: list[SparseVec | None] = [None] * len(texts)
        for batch in length_sorted_batches([len(x) for x in ids], self.cfg.max_batch_tokens):
            enc = self.tokenizer.pad({"input_ids": [ids[i] for i in batch]}, padding=True, return_tensors="pt")
            enc = enc.to(self.device)
            with torch.inference_mode():
                out = self.model(**enc, output_hidden_states=True, return_dict=True)
                cls = out.hidden_states[-1][:, 0].float()
                d = torch.nn.functional.normalize(cls, dim=-1)
                w = torch.relu(out.logits).squeeze(-1).float()
            if not (torch.isfinite(d).all() and torch.isfinite(w).all()):
                raise RuntimeError(f"non-finite encoder output (dense or sparse) for batch indices {batch}")
            d, w = d.cpu().numpy(), w.cpu()
            for j, i in enumerate(batch):
                dense[i] = d[j]
                wj = w[j, : len(ids[i])].tolist()
                sparse[i] = token_weights_to_dict(wj, ids[i], self.id_to_str, self.skip_ids)
                sparse_id[i] = token_weights_to_dict(wj, ids[i], self.id_keys, self.skip_ids)
        return dense, sparse, sparse_id


class CrossEncoderReranker:
    def __init__(self, cfg: Config, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        name, rev, trc = model_sources(cfg)["reranker"]
        self.tokenizer, self.model = _load(AutoModelForSequenceClassification, name, rev, trc, device)

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        ids = tokenize_pairs(self.tokenizer, pairs, self.cfg.max_length)
        scores = np.zeros(len(pairs), dtype=np.float32)
        for batch in length_sorted_batches([len(x) for x in ids], self.cfg.max_batch_tokens):
            enc = self.tokenizer.pad({"input_ids": [ids[i] for i in batch]}, padding=True, return_tensors="pt")
            enc = enc.to(self.device)
            with torch.inference_mode():
                logits = self.model(**enc, return_dict=True).logits.view(-1).float()
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"non-finite reranker logits for batch indices {batch}")
            scores[batch] = logits.cpu().numpy()
        return scores
