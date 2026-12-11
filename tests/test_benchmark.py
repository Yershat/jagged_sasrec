"""Smoke test of the benchmark script: profiler, fused AdamW flag, memory split and time to target (CPU)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))


def test_benchmark_profile_and_time_to_target(tmp_path):
    import kaggle_benchmark

    out = tmp_path / "res"
    kaggle_benchmark.main(
        [
            "--dataset", "synthetic", "--device", "cpu", "--variants", "jagged,jagged_padded",
            "--epochs", "2", "--eval-every", "1", "--max-seq-len", "30",
            "--d-model", "16", "--num-heads", "1", "--num-layers", "1", "--num-workers", "0",
            "--similarity", "dot", "--temperature", "1", "--fused-adam", "--profile-steps", "2",
            "--infer-repeats", "1", "--out-dir", str(out),
        ]
    )  # fmt: skip
    r = json.loads((out / "results.json").read_text())
    effs = [r["results"][v]["efficiency"] for v in ("jagged", "jagged_padded")]
    assert r["target_val_ndcg@10"] > 0 and effs[0]["time_to_target_s"] is not None
    for e in effs:
        assert e["prof_step_ms"] > 0 and e["prof_steps"] == 2
        assert "train_step_peak_alloc_mib" in e and "val_eval_peak_alloc_mib" in e
    assert (out / "profile_jagged.txt").exists()
