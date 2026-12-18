# L4 MLDR Dev Report (doc_max_len=8192, U=600)

- **Run ID**: `l4_600_20261218_main`
- **Manifest SHA-256**: `3e144bc9708c95edfaa8e092dddc5ac15e379b5288497263b81f392343abb466`
- **Dev Split SHA-256**: `ff879286eef83baaf17c754bc5fa4bd050369511de1e3de0069cc0adf792bb42`
- **Doc Max Len (locked before train)**: `8192`
- **Primary Result (300 test-half, Hybrid All macro nDCG@10 × 100)**: A = `38.30`, B50 = `38.60`, Δ = `+0.30`, 95% CI = `[-1.27, +1.86]`, verdict = `inconclusive`

## Primary Comparison: 300 Dev Test-Half Queries (doc_max_len=8192)

| Method | Metric | Scope | Queries | A | B50 | Δ (B50 - A) | 95% CI | Verdict |
|---|---|---|---:|---:|---:|---:|---|---|
| hybrid_all | ndcg@10_x100 | hi | 100 | 29.97 | 30.16 | +0.18 | [-1.82, +2.33] | inconclusive |
| hybrid_all | ndcg@10_x100 | ko | 100 | 28.60 | 29.84 | +1.24 | [-1.60, +4.14] | inconclusive |
| hybrid_all | ndcg@10_x100 | fr | 100 | 56.33 | 55.81 | -0.52 | [-3.64, +2.59] | inconclusive |
| hybrid_all | ndcg@10_x100 | macro | 300 | 38.30 | 38.60 | +0.30 | [-1.27, +1.86] | inconclusive |
| dense | ndcg@10_x100 | hi | 100 | 29.59 | 29.11 | -0.48 | [-1.74, +0.65] | secondary |
| dense | ndcg@10_x100 | ko | 100 | 34.51 | 34.99 | +0.48 | [-1.16, +2.08] | secondary |
| dense | ndcg@10_x100 | fr | 100 | 59.51 | 59.64 | +0.13 | [-1.27, +1.53] | secondary |
| dense | ndcg@10_x100 | macro | 300 | 41.20 | 41.25 | +0.04 | [-0.77, +0.85] | secondary |
| sparse | ndcg@10_x100 | hi | 100 | 5.52 | 3.79 | -1.73 | [-4.85, +0.74] | secondary |
| sparse | ndcg@10_x100 | ko | 100 | 2.95 | 4.19 | +1.24 | [-0.89, +3.51] | secondary |
| sparse | ndcg@10_x100 | fr | 100 | 17.12 | 18.28 | +1.15 | [-1.35, +3.86] | secondary |
| sparse | ndcg@10_x100 | macro | 300 | 8.53 | 8.76 | +0.22 | [-1.28, +1.68] | secondary |
| colbert | ndcg@10_x100 | hi | 100 | 34.66 | 33.35 | -1.31 | [-3.02, -0.03] | secondary |
| colbert | ndcg@10_x100 | ko | 100 | 33.22 | 33.88 | +0.66 | [-1.10, +2.58] | secondary |
| colbert | ndcg@10_x100 | fr | 100 | 61.63 | 59.96 | -1.68 | [-3.70, +0.05] | secondary |
| colbert | ndcg@10_x100 | macro | 300 | 43.17 | 42.40 | -0.78 | [-1.80, +0.20] | secondary |
| dense_sparse | ndcg@10_x100 | hi | 100 | 21.56 | 20.70 | -0.86 | [-3.04, +1.13] | secondary |
| dense_sparse | ndcg@10_x100 | ko | 100 | 21.61 | 22.42 | +0.82 | [-1.51, +3.32] | secondary |
| dense_sparse | ndcg@10_x100 | fr | 100 | 39.63 | 40.14 | +0.51 | [-3.03, +4.09] | secondary |
| dense_sparse | ndcg@10_x100 | macro | 300 | 27.60 | 27.75 | +0.15 | [-1.44, +1.72] | secondary |
| dense | recall@200_x100 | hi | 100 | 67.00 | 66.00 | -1.00 | [-5.00, +2.00] | secondary |
| dense | recall@200_x100 | ko | 100 | 73.00 | 74.00 | +1.00 | [+0.00, +3.00] | secondary |
| dense | recall@200_x100 | fr | 100 | 89.00 | 88.00 | -1.00 | [-3.00, +0.00] | secondary |
| dense | recall@200_x100 | macro | 300 | 76.33 | 76.00 | -0.33 | [-1.67, +1.00] | secondary |

## Descriptive Comparison: All 600 Dev Queries (doc_max_len=8192)

| Method | Metric | Scope | Queries | A | B50 | Δ (B50 - A) | 95% CI | Verdict |
|---|---|---|---:|---:|---:|---:|---|---|
| hybrid_all | ndcg@10_x100 | hi | 200 | 26.70 | 27.66 | +0.96 | [-0.68, +2.63] | inconclusive |
| hybrid_all | ndcg@10_x100 | ko | 200 | 30.07 | 31.70 | +1.63 | [-0.67, +3.91] | inconclusive |
| hybrid_all | ndcg@10_x100 | fr | 200 | 55.36 | 54.95 | -0.41 | [-2.81, +1.96] | inconclusive |
| hybrid_all | ndcg@10_x100 | macro | 600 | 37.38 | 38.11 | +0.73 | [-0.54, +1.97] | inconclusive |
| dense | ndcg@10_x100 | hi | 200 | 28.32 | 27.87 | -0.45 | [-1.41, +0.44] | secondary |
| dense | ndcg@10_x100 | ko | 200 | 36.05 | 36.32 | +0.27 | [-1.08, +1.61] | secondary |
| dense | ndcg@10_x100 | fr | 200 | 57.91 | 58.11 | +0.20 | [-0.91, +1.28] | secondary |
| dense | ndcg@10_x100 | macro | 600 | 40.76 | 40.77 | +0.01 | [-0.66, +0.65] | secondary |
| sparse | ndcg@10_x100 | hi | 200 | 5.66 | 4.50 | -1.16 | [-2.94, +0.38] | secondary |
| sparse | ndcg@10_x100 | ko | 200 | 3.44 | 3.77 | +0.33 | [-1.16, +1.81] | secondary |
| sparse | ndcg@10_x100 | fr | 200 | 15.69 | 16.35 | +0.66 | [-1.05, +2.42] | secondary |
| sparse | ndcg@10_x100 | macro | 600 | 8.27 | 8.21 | -0.06 | [-1.01, +0.87] | secondary |
| colbert | ndcg@10_x100 | hi | 200 | 30.78 | 30.48 | -0.29 | [-1.65, +1.01] | secondary |
| colbert | ndcg@10_x100 | ko | 200 | 35.30 | 35.91 | +0.61 | [-0.69, +2.03] | secondary |
| colbert | ndcg@10_x100 | fr | 200 | 61.74 | 60.49 | -1.25 | [-2.56, -0.05] | secondary |
| colbert | ndcg@10_x100 | macro | 600 | 42.60 | 42.30 | -0.31 | [-1.09, +0.46] | secondary |
| dense_sparse | ndcg@10_x100 | hi | 200 | 18.37 | 18.49 | +0.13 | [-1.31, +1.56] | secondary |
| dense_sparse | ndcg@10_x100 | ko | 200 | 21.97 | 21.72 | -0.25 | [-2.52, +1.92] | secondary |
| dense_sparse | ndcg@10_x100 | fr | 200 | 37.61 | 37.90 | +0.29 | [-2.24, +2.80] | secondary |
| dense_sparse | ndcg@10_x100 | macro | 600 | 25.98 | 26.04 | +0.06 | [-1.19, +1.29] | secondary |
| dense | recall@200_x100 | hi | 200 | 68.50 | 68.50 | +0.00 | [-2.00, +2.00] | secondary |
| dense | recall@200_x100 | ko | 200 | 76.50 | 78.00 | +1.50 | [+0.00, +3.50] | secondary |
| dense | recall@200_x100 | fr | 200 | 90.50 | 89.50 | -1.00 | [-2.50, +0.00] | secondary |
| dense | recall@200_x100 | macro | 600 | 78.50 | 78.67 | +0.17 | [-0.83, +1.17] | secondary |

## Training & Pilot Telemetry

```json
{
  "run_meta": {
    "run_id": "l4_600_20261218_main",
    "started_at_vn": "2026-12-18T12:57:23.592818+07:00",
    "gpu": "NVIDIA L4",
    "vram_bytes": 23659151360,
    "vram_gib": 22.034,
    "host_mem_avail_gib": 50.44,
    "manifest_path": "tier_target/train_manifest.jsonl",
    "manifest_sha256": "3e144bc9708c95edfaa8e092dddc5ac15e379b5288497263b81f392343abb466",
    "dev_split_sha256": "ff879286eef83baaf17c754bc5fa4bd050369511de1e3de0069cc0adf792bb42",
    "total_updates": 600,
    "warmup_ratio": 0.08,
    "split_ratio": 0.35,
    "learning_rate": 1e-05,
    "query_max_len": 512,
    "passage_max_len": 512,
    "batch_size": 2,
    "grad_accum": 4,
    "skd_alpha": 0.5,
    "checkpoint_interval": 150,
    "remaining_cu": null,
    "cu_per_hour": null,
    "locked_total_updates": 600,
    "locked_sub_batch_size": 2,
    "locked_doc_max_len": 8192,
    "eval_timings_sec": {
      "branch_a": 7750.095784205998,
      "branch_b": 7768.476044302999
    },
    "completed_at_vn": "2026-12-18T19:18:38.473225+07:00"
  },
  "pilot_summary": {
    "hours_until_target_vn": 9.492851955277777,
    "cu_hours": null,
    "available_hours_H": 9.492851955277777,
    "fixed_overhead_hours_F": 1.5,
    "safety_factor": 1.2,
    "worst_sec_per_update_t": 6.534102434000033,
    "requested_total_updates": 600,
    "selected_total_updates": 600,
    "selected_doc_max_len": 8192,
    "approved_to_train": true,
    "requires_user_approval_for_fallback": false,
    "reason": "U=600 fits H=9.49h at doc_max_len=8192.",
    "projections": {
      "600": {
        "total_updates": 600,
        "warmup_ratio": 0.08,
        "split_ratio": 0.35,
        "warmup_steps": 48,
        "split_update": 210,
        "executed_updates": 990,
        "queries_per_lang": 1600,
        "b50_skd_forwards": 1560,
        "best_fitting_doc_len": 8192,
        "by_doc_len": {
          "8192": {
            "eval_hours_per_ckpt": 2.1970011354279726,
            "train_hours_raw": 1.796878169350009,
            "needed_hours_total": 8.929056528247145,
            "available_hours": 9.492851955277777,
            "margin_hours": 0.563795427030632,
            "fits": true
          },
          "2048": {
            "eval_hours_per_ckpt": 0.5777410389139181,
            "train_hours_raw": 1.796878169350009,
            "needed_hours_total": 5.0428322966134145,
            "available_hours": 9.492851955277777,
            "margin_hours": 4.450019658664362,
            "fits": true
          }
        }
      },
      "420": {
        "total_updates": 420,
        "warmup_ratio": 0.08,
        "split_ratio": 0.35,
        "warmup_steps": 34,
        "split_update": 147,
        "executed_updates": 693,
        "queries_per_lang": 1120,
        "b50_skd_forwards": 1092,
        "best_fitting_doc_len": 8192,
        "by_doc_len": {
          "8192": {
            "eval_hours_per_ckpt": 2.1970011354279726,
            "train_hours_raw": 1.2578147185450061,
            "needed_hours_total": 8.28218038728114,
            "available_hours": 9.492851955277777,
            "margin_hours": 1.210671567996636,
            "fits": true
          },
          "2048": {
            "eval_hours_per_ckpt": 0.5777410389139181,
            "train_hours_raw": 1.2578147185450061,
            "needed_hours_total": 4.3959561556474105,
            "available_hours": 9.492851955277777,
            "margin_hours": 5.096895799630366,
            "fits": true
          }
        }
      },
      "300": {
        "total_updates": 300,
        "warmup_ratio": 0.08,
        "split_ratio": 0.35,
        "warmup_steps": 24,
        "split_update": 105,
        "executed_updates": 495,
        "queries_per_lang": 800,
        "b50_skd_forwards": 780,
        "best_fitting_doc_len": 8192,
        "by_doc_len": {
          "8192": {
            "eval_hours_per_ckpt": 2.1970011354279726,
            "train_hours_raw": 0.8984390846750046,
            "needed_hours_total": 7.850929626637139,
            "available_hours": 9.492851955277777,
            "margin_hours": 1.6419223286406375,
            "fits": true
          },
          "2048": {
            "eval_hours_per_ckpt": 0.5777410389139181,
            "train_hours_raw": 0.8984390846750046,
            "needed_hours_total": 3.964705395003409,
            "available_hours": 9.492851955277777,
            "margin_hours": 5.528146560274368,
            "fits": true
          }
        }
      }
    }
  },
  "train_telemetry": {
    "shared": {
      "phase": "shared",
      "start_step": 0,
      "end_step": 210,
      "batch_cursor": 840,
      "skd_alpha": 0.0,
      "skd_active_forwards": 0,
      "precision": "bf16",
      "resumed_from": null
    },
    "branch_a": {
      "phase": "branch_a",
      "start_step": 210,
      "end_step": 600,
      "batch_cursor": 2400,
      "skd_alpha": 0.0,
      "skd_active_forwards": 0,
      "precision": "bf16",
      "resumed_from": "/content/train_out/_shared_split_stage/step_0210"
    },
    "branch_b": {
      "phase": "branch_b",
      "start_step": 210,
      "end_step": 600,
      "batch_cursor": 2400,
      "skd_alpha": 0.5,
      "skd_active_forwards": 1560,
      "precision": "bf16",
      "resumed_from": "/content/train_out/_shared_split_stage/step_0210"
    },
    "total_train_wall_sec": 7053.179549868,
    "finished_train_vn": "2026-12-18T14:57:58.936279+07:00"
  }
}
```
