"""Smoke test of the benchmark script: token-budget variant, profiler, time to target (CPU, synthetic data)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))


def test_benchmark_budget_profile_and_time_to_target(tmp_path):
    import kaggle_benchmark

    out = tmp_path / "res"
    kaggle_benchmark.main(
        [
            "--dataset", "synthetic", "--device", "cpu", "--variants", "jagged,jagged_budget",
            "--epochs", "2", "--budget-epochs", "3", "--eval-every", "1", "--max-seq-len", "30",
            "--d-model", "16", "--num-heads", "1", "--num-layers", "1", "--num-workers", "0",
            "--similarity", "dot", "--temperature", "1", "--fused-adam", "--profile-steps", "2", "--patience", "1", "--budget-patience", "0",
            "--infer-repeats", "1", "--out-dir", str(out),
        ]
    )  # fmt: skip
    r = json.loads((out / "results.json").read_text())
    jagged, budget = r["results"]["jagged"]["efficiency"], r["results"]["jagged_budget"]["efficiency"]
    assert budget["epochs_run"] == 3  # --budget-patience 0: never stops early
    assert "train_step_peak_alloc_mib" in jagged and "val_eval_peak_alloc_mib" in jagged
    # the budget variant packs more tokens into each step (default budget = batch_size * max_seq_len)
    assert budget["tokens_per_step"] > jagged["tokens_per_step"]
    assert budget["warmup_steps"] > 0 and budget["lr"] > jagged["lr"]
    assert r["target_val_ndcg@10"] > 0 and jagged["time_to_target_s"] is not None
    for e in (jagged, budget):
        assert e["prof_step_ms"] > 0 and e["prof_steps"] == 2
    assert (out / "profile_jagged_budget.txt").exists()
