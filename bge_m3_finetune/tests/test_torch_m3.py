"""Pre-pilot PyTorch + FlagEmbedding verification tests (run on Colab CPU/GPU before pilot)."""

import tempfile
import unittest
from pathlib import Path

from bge_m3_repro.checkpoint_utils import linear_warmup_decay_multiplier, verify_checksums
from bge_m3_repro.config import TrainingConfig
from bge_m3_repro.losses import SKDStepTracker, compute_m3_loss_reference, compute_m3_loss_torch

try:
    import torch

    HAS_TORCH = hasattr(torch, "Tensor") and hasattr(torch, "manual_seed")
except ImportError:
    HAS_TORCH = False

try:
    from FlagEmbedding.finetune.embedder.encoder_only.m3.modeling import (
        EncoderOnlyEmbedderM3Model,
    )
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    HAS_FLAG = True
except ImportError:
    HAS_FLAG = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestTorchM3Loss(unittest.TestCase):
    def test_torch_loss_matches_reference_and_teacher_detached(self) -> None:
        torch.manual_seed(0)
        d = torch.tensor([[2.0, 0.5, -1.0], [0.3, 1.2, -0.4]], requires_grad=True)
        s = torch.tensor([[1.0, 0.0, -0.5], [-0.2, 0.8, 0.1]], requires_grad=True)
        m = torch.tensor([[1.5, 0.2, 0.0], [0.4, 0.9, -0.3]], requires_grad=True)
        targets = torch.tensor([0, 1], dtype=torch.long)

        for use_skd in (False, True):
            loss_t, stats_t = compute_m3_loss_torch(d, s, m, targets, use_self_distill=use_skd)
            ref = compute_m3_loss_reference(
                d.detach().tolist(),
                s.detach().tolist(),
                m.detach().tolist(),
                targets.tolist(),
                use_self_distill=use_skd,
            )
            self.assertAlmostEqual(float(loss_t.item()), ref["loss"], places=5)
            self.assertAlmostEqual(float(stats_t["l0"].item()), ref["l0"], places=5)
            self.assertAlmostEqual(float(stats_t["l1"].item()), ref["l1"], places=5)

        # Verify gradients on D, S, M are finite and match detached teacher expectation
        d.grad = s.grad = m.grad = None
        loss_skd, _ = compute_m3_loss_torch(d, s, m, targets, use_self_distill=True)
        loss_skd.backward()
        for t in (d, s, m):
            self.assertIsNotNone(t.grad)
            self.assertTrue(torch.isfinite(t.grad).all())

        # Analytical gradient sanity check: changing teacher T without detaching would alter grad
        # Compare against explicit detached teacher target
        with torch.no_grad():
            t_probs = torch.softmax((d + 0.3 * s + m).detach(), dim=-1)
        d2 = d.detach().clone().requires_grad_(True)
        s2 = s.detach().clone().requires_grad_(True)
        m2 = m.detach().clone().requires_grad_(True)
        e2 = d2 + 0.3 * s2 + m2
        l0 = (
            torch.nn.functional.cross_entropy(d2, targets)
            + 0.1 * torch.nn.functional.cross_entropy(s2, targets)
            + torch.nn.functional.cross_entropy(m2, targets)
            + torch.nn.functional.cross_entropy(e2, targets)
        ) / 4.0
        l1 = (
            -(t_probs * torch.nn.functional.log_softmax(d2, dim=-1)).sum(-1).mean()
            - 0.1 * (t_probs * torch.nn.functional.log_softmax(s2, dim=-1)).sum(-1).mean()
            - (t_probs * torch.nn.functional.log_softmax(m2, dim=-1)).sum(-1).mean()
        ) / 3.0
        ((l0 + l1) / 2.0).backward()
        self.assertTrue(torch.allclose(d.grad, d2.grad, atol=1e-6))
        self.assertTrue(torch.allclose(s.grad, s2.grad, atol=1e-6))
        self.assertTrue(torch.allclose(m.grad, m2.grad, atol=1e-6))

        # Verify skd_alpha=0.25 equals 0.75*l0 + 0.25*l1 and grad(0.25) == 0.5*grad(0) + 0.5*grad(0.5)
        d.grad = s.grad = m.grad = None
        l0_t, _ = compute_m3_loss_torch(d, s, m, targets, use_self_distill=False)
        l0_t.backward()
        g0 = (d.grad.clone(), s.grad.clone(), m.grad.clone())

        d.grad = s.grad = m.grad = None
        l50_t, _ = compute_m3_loss_torch(d, s, m, targets, use_self_distill=True, skd_alpha=0.5)
        l50_t.backward()
        g50 = (d.grad.clone(), s.grad.clone(), m.grad.clone())

        d.grad = s.grad = m.grad = None
        l25_t, stats25 = compute_m3_loss_torch(d, s, m, targets, use_self_distill=True, skd_alpha=0.25)
        l25_t.backward()
        self.assertAlmostEqual(
            float(l25_t.item()),
            0.75 * float(stats25["l0"].item()) + 0.25 * float(stats25["l1"].item()),
            places=6,
        )
        self.assertTrue(torch.allclose(d.grad, 0.5 * (g0[0] + g50[0]), atol=1e-6))
        self.assertTrue(torch.allclose(s.grad, 0.5 * (g0[1] + g50[1]), atol=1e-6))
        self.assertTrue(torch.allclose(m.grad, 0.5 * (g0[2] + g50[2]), atol=1e-6))


@unittest.skipUnless(HAS_TORCH and HAS_FLAG, "PyTorch + FlagEmbedding required")
class TestFlagEmbeddingM3Integration(unittest.TestCase):
    def test_tiny_m3_grads_padding_duplicate_tokens_and_resume(self) -> None:
        from transformers import XLMRobertaConfig, XLMRobertaModel
        from bge_m3_repro.train_m3 import save_full_checkpoint

        torch.manual_seed(42)
        cfg_xlm = XLMRobertaConfig(
            vocab_size=64,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
        )
        base = XLMRobertaModel(cfg_xlm)
        sparse_head = torch.nn.Linear(16, 1)
        # Ensure ReLU(sparse_linear(hidden)) is active on synthetic tiny inputs
        sparse_head.bias.data.fill_(0.5)
        base_dict = {
            "model": base,
            "colbert_linear": torch.nn.Linear(16, 16),
            "sparse_linear": sparse_head,
        }

        class _DummyTok:
            pad_token_id = 1
            cls_token_id = 0
            eos_token_id = 2
            unk_token_id = 3

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "dummy_tok.json").write_text("{}", encoding="utf-8")

        tok = _DummyTok()
        model = EncoderOnlyEmbedderM3Model(
            base_model=base_dict,
            tokenizer=tok,
            negatives_cross_device=False,
            temperature=0.02,
            sub_batch_size=1,
            sentence_pooling_method="cls",
            normalize_embeddings=True,
            unified_finetuning=True,
            use_self_distill=False,
            self_distill_start_step=0,
        )

        # Duplicate token IDs (e.g. token 7 repeated) + padding (token 1)
        queries = {
            "input_ids": torch.tensor([[0, 7, 7, 2, 1], [0, 8, 9, 2, 1]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 0]]),
        }
        passages = {
            "input_ids": torch.tensor([[0, 7, 10, 7, 2, 1]] * 4),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0]] * 4),
        }

        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=lambda s: linear_warmup_decay_multiplier(s, 1, 10)
        )
        tracker = SKDStepTracker()
        out = model(queries=queries, passages=passages, teacher_scores=None)
        tracker.step_forward()
        out.loss.backward()

        # Encoder, sparse_linear, colbert_linear must all have finite non-zero gradients
        self.assertIsNotNone(model.sparse_linear.weight.grad)
        self.assertIsNotNone(model.colbert_linear.weight.grad)
        self.assertTrue(torch.isfinite(model.sparse_linear.weight.grad).all())
        self.assertTrue(torch.isfinite(model.colbert_linear.weight.grad).all())
        self.assertGreater(float(model.sparse_linear.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.colbert_linear.weight.grad.abs().sum().item()), 0.0)
        opt.step()
        sched.step()

        # Verify custom skd_alpha forward equivalence at alpha=0, 0.50, and 0.25
        from bge_m3_repro.train_m3 import verify_skd_forward_equivalence

        equiv = verify_skd_forward_equivalence(
            model,
            {"queries": queries, "passages": passages},
            amp_dtype=None,
        )
        self.assertLessEqual(equiv["diff_loss_alpha0"], 1e-5)
        self.assertLessEqual(equiv["diff_loss_alpha50"], 1e-5)
        self.assertLessEqual(equiv["diff_grad_alpha25_linear"], 1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "step_0001"
            save_full_checkpoint(
                ckpt_dir,
                model,
                tok,
                opt,
                sched,
                None,
                tracker,
                global_step=1,
                batch_cursor=1,
                cfg=TrainingConfig(total_updates=10),
                manifest_sha256="abc",
                phase="shared",
            )
            self.assertEqual(verify_checksums(ckpt_dir), [])
            self.assertTrue((ckpt_dir / "sparse_linear.pt").is_file())
            self.assertTrue((ckpt_dir / "colbert_linear.pt").is_file())

            # Reload into fresh model and verify SKD toggle vs non-SKD from identical checkpoint
            from bge_m3_repro.checkpoint_utils import restore_rng_state

            def _load_resumed(skd_on: bool):
                enc = XLMRobertaModel.from_pretrained(ckpt_dir / "encoder")
                sp = torch.nn.Linear(16, 1)
                cb = torch.nn.Linear(16, 16)
                sp.load_state_dict(torch.load(ckpt_dir / "sparse_linear.pt", map_location="cpu", weights_only=True))
                cb.load_state_dict(torch.load(ckpt_dir / "colbert_linear.pt", map_location="cpu", weights_only=True))
                m = EncoderOnlyEmbedderM3Model(
                    base_model={"model": enc, "colbert_linear": cb, "sparse_linear": sp},
                    tokenizer=tok,
                    negatives_cross_device=False,
                    temperature=0.02,
                    sub_batch_size=1,
                    sentence_pooling_method="cls",
                    normalize_embeddings=True,
                    unified_finetuning=True,
                    use_self_distill=skd_on,
                    self_distill_start_step=-1 if skd_on else 0,
                )
                m.step = 1
                st = torch.load(ckpt_dir / "training_state.pt", map_location="cpu", weights_only=False)
                restore_rng_state(st["rng_state"])
                o = torch.optim.AdamW(m.parameters(), lr=1e-4)
                o.load_state_dict(st["optimizer"])
                sc = torch.optim.lr_scheduler.LambdaLR(
                    o, lr_lambda=lambda s: linear_warmup_decay_multiplier(s, 1, 10)
                )
                sc.load_state_dict(st["scheduler"])
                return m, o, sc

            m_a, _, sc_a = _load_resumed(False)
            m_b, _, sc_b = _load_resumed(True)
            self.assertAlmostEqual(sc_a.get_last_lr()[0], sc_b.get_last_lr()[0], places=12)
            m_a.eval()
            m_b.eval()
            # In train mode, forward computes loss and increments m.step
            m_a.train()
            m_b.train()
            loss_a = float(m_a(queries=queries, passages=passages).loss.item())
            loss_b = float(m_b(queries=queries, passages=passages).loss.item())
            self.assertEqual(m_a.step, 2)
            self.assertEqual(m_b.step, 2)
            self.assertNotAlmostEqual(loss_a, loss_b, places=6)

    def test_fast_eval_chunk_resume_parity(self) -> None:
        from bge_m3_repro.fast_eval_mldr import evaluate_language_fast

        torch.manual_seed(7)

        class _TinyTok:
            pad_token_id = 1
            cls_token_id = 0
            eos_token_id = 2
            unk_token_id = 3

        class _TinyM3Infer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(32, 8)

            def forward(self, inp, return_dense=False, return_sparse=False, return_colbert_vecs=False):
                x = self.emb(inp["input_ids"])
                mask = inp["attention_mask"]
                out = {}
                if return_dense:
                    out["dense_vecs"] = torch.nn.functional.normalize(x[:, 0], dim=-1)
                if return_sparse:
                    out["sparse_vecs"] = torch.relu(x[..., 0]) * mask.float()
                if return_colbert_vecs:
                    c = torch.nn.functional.normalize(x[:, 1:], dim=-1)
                    out["colbert_vecs"] = c * mask[:, 1:].unsqueeze(-1).float()
                return out

        class _TinyFlag:
            def __init__(self) -> None:
                self.tokenizer = _TinyTok()
                self.model = _TinyM3Infer()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = root / "hi_tokenized.pt"
            torch.save(
                {
                    "lang": "hi",
                    "doc_max_len": 16,
                    "query_max_len": 8,
                    "docids": ["d0", "d1", "d2", "d3", "d4"],
                    "doc_tokens": [
                        [0, 5, 6, 7, 8, 2],
                        [0, 5, 9, 10, 2],
                        [0, 11, 12, 2],
                        [0, 13, 14, 2],
                        [0, 15, 16, 2],
                    ],
                    "doc_lens": [6, 5, 4, 4, 4],
                    "eval_qids": ["q0", "q1"],
                    "query_tokens": [[0, 5, 6, 2], [0, 11, 12, 2]],
                    "qrels": {"q0": {"d0": 1}, "q1": {"d2": 1}},
                },
                tok_path,
            )
            fm = _TinyFlag()
            res_full = evaluate_language_fast(
                flag_model=fm,
                tokenized_path=tok_path,
                raw_mldr_dir=root,
                ckpt_dir=root / "ckpt_full",
                drive_ckpt_dir=root / "drive_ckpt",
                colbert_eos_trim=0,
                max_tokens_per_batch=16,
                max_batch_size=2,
                chunk_docs=2,
                verify_parity_samples=0,
            )
            # Simulate interrupted run where pass1_chunk_0000 and pass2_chunk_0000 already exist on Drive
            ckpt_res = root / "ckpt_resumed"
            res_resumed = evaluate_language_fast(
                flag_model=fm,
                tokenized_path=tok_path,
                raw_mldr_dir=root,
                ckpt_dir=ckpt_res,
                drive_ckpt_dir=root / "drive_ckpt",
                colbert_eos_trim=0,
                max_tokens_per_batch=16,
                max_batch_size=2,
                chunk_docs=2,
                verify_parity_samples=0,
            )
            self.assertEqual(res_full["summary"], res_resumed["summary"])
            self.assertTrue((root / "drive_ckpt" / "pass1_chunk_0000.pt").is_file())
            self.assertTrue((root / "drive_ckpt" / "pass2_chunk_0000.pt").is_file())
            self.assertIn("q0", res_full["raw_candidates"])
            self.assertEqual(len(res_full["raw_candidates"]["q0"]["docids"]), 5)

            # Verify split mismatch and cache fingerprint isolation raise/recompute properly
            with self.assertRaises(ValueError):
                evaluate_language_fast(
                    flag_model=fm,
                    tokenized_path=tok_path,
                    raw_mldr_dir=root,
                    ckpt_dir=root / "ckpt_mismatch",
                    expected_split="dev",
                    verify_parity_samples=0,
                )

    def test_stream_pretokenized_batches_splits_only_failing_batch_on_oom(self) -> None:
        from bge_m3_repro.fast_eval_mldr import _stream_pretokenized_batches

        class _Tok:
            pad_token_id = 1

        class _OomOnMulti(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.calls = []

            def forward(self, inp, **kwargs):
                bs, seq_len = inp["input_ids"].shape
                self.calls.append((bs, seq_len))
                if bs > 1:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
                return {"ok": torch.ones((bs, 2))}

        class _Flag:
            def __init__(self) -> None:
                self.tokenizer = _Tok()
                self.model = _OomOnMulti()

        fm = _Flag()
        seen_indices = []
        seqs = [[0, 4, 5, 2], [0, 6, 7, 2], [0, 8, 9, 2]]  # 3 seqs of len 4 -> initial batch [0, 1] and [2]
        used_tok, _ = _stream_pretokenized_batches(
            fm,
            seqs,
            pad_token_id=1,
            max_tokens=8,
            max_batch_size=4,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
            device=torch.device("cpu"),
            on_batch=lambda idxs, inp, out: seen_indices.extend(idxs),
        )
        self.assertEqual(seen_indices, [0, 1, 2])
        self.assertLessEqual(used_tok, 4)
        # First call attempted bs=2 -> OOM; then split into singleton calls without discarding anything
        self.assertEqual(fm.model.calls, [(2, 4), (1, 4), (1, 4), (1, 4)])

    def test_run_training_phase_auto_resume_shared_and_branches(self) -> None:
        import json
        from unittest.mock import patch
        from transformers import XLMRobertaConfig, XLMRobertaModel
        from bge_m3_repro.train_m3 import run_training_phase

        class _WordTok:
            pad_token_id = 1
            cls_token_id = 0
            eos_token_id = 2
            unk_token_id = 3

            def __call__(self, texts, padding=True, truncation=True, max_length=32, return_tensors="pt"):
                seqs = [[0] + [4 + (sum(ord(c) for c in t.split()[0]) % 20), 5, 2] for t in texts]
                max_l = max(len(s) for s in seqs)
                ids = [s + [1] * (max_l - len(s)) for s in seqs]
                mask = [[1] * len(s) + [0] * (max_l - len(s)) for s in seqs]
                return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "tok.json").write_text("{}", encoding="utf-8")

        tok = _WordTok()

        def _fake_build(cfg, use_self_distill, self_distill_start_step, init_dir=None):
            if init_dir is not None:
                base = XLMRobertaModel.from_pretrained(init_dir / "encoder")
                sp = torch.nn.Linear(16, 1)
                cb = torch.nn.Linear(16, 16)
                sp.load_state_dict(torch.load(init_dir / "sparse_linear.pt", map_location="cpu", weights_only=True))
                cb.load_state_dict(torch.load(init_dir / "colbert_linear.pt", map_location="cpu", weights_only=True))
            else:
                torch.manual_seed(cfg.seed)
                base = XLMRobertaModel(
                    XLMRobertaConfig(
                        vocab_size=64,
                        hidden_size=16,
                        num_hidden_layers=1,
                        num_attention_heads=2,
                        intermediate_size=32,
                        pad_token_id=1,
                        bos_token_id=0,
                        eos_token_id=2,
                    )
                )
                sp = torch.nn.Linear(16, 1)
                cb = torch.nn.Linear(16, 16)
            m = EncoderOnlyEmbedderM3Model(
                base_model={"model": base, "colbert_linear": cb, "sparse_linear": sp},
                tokenizer=tok,
                negatives_cross_device=False,
                temperature=cfg.temperature,
                sub_batch_size=cfg.sub_batch_size,
                sentence_pooling_method=cfg.sentence_pooling_method,
                normalize_embeddings=cfg.normalized,
                unified_finetuning=cfg.unified_finetuning,
                use_self_distill=use_self_distill,
                self_distill_start_step=self_distill_start_step,
            )
            return m, tok

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            rows = []
            for b_idx in range(16):
                rows.append(
                    json.dumps(
                        {
                            "batch_idx": b_idx,
                            "lang": "hi",
                            "query": f"q{b_idx} text",
                            "pos": {"text": f"p{b_idx} text"},
                            "negs": [{"text": f"n{b_idx}_{k}"} for k in range(3)],
                        }
                    )
                )
            manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")

            cfg = TrainingConfig(
                total_updates=8,
                warmup_ratio=0.25,
                split_ratio=0.5,
                checkpoint_interval=2,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=2,
                gradient_checkpointing=False,
                use_bf16=False,
            )
            out_dir = root / "out"
            with patch("bge_m3_repro.train_m3.build_flag_m3_model", side_effect=_fake_build):
                s1 = run_training_phase("shared", manifest, out_dir, cfg, stop_after_update=2)
                self.assertEqual((s1["start_step"], s1["end_step"]), (0, 2))
                s2 = run_training_phase("shared", manifest, out_dir, cfg)
                self.assertEqual((s2["start_step"], s2["end_step"]), (2, 4))
                self.assertEqual(s2["batch_cursor"], 8)

                shared_4 = out_dir / "shared" / "step_0004"
                a1 = run_training_phase("branch_a", manifest, out_dir, cfg, resume_dir=shared_4, stop_after_update=6)
                self.assertEqual((a1["start_step"], a1["end_step"], a1["skd_active_forwards"]), (4, 6, 0))
                a2 = run_training_phase("branch_a", manifest, out_dir, cfg, resume_dir=shared_4)
                self.assertEqual((a2["start_step"], a2["end_step"], a2["skd_active_forwards"]), (6, 8, 0))

                b1 = run_training_phase("branch_b", manifest, out_dir, cfg, resume_dir=shared_4, stop_after_update=6)
                self.assertEqual((b1["start_step"], b1["end_step"], b1["skd_active_forwards"]), (4, 6, 4))
                b2 = run_training_phase("branch_b", manifest, out_dir, cfg, resume_dir=shared_4)
                self.assertEqual((b2["start_step"], b2["end_step"], b2["skd_active_forwards"]), (6, 8, 8))


if __name__ == "__main__":
    unittest.main()
