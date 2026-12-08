import torch

from jagged_sasrec import SasRecConfig
from jagged_sasrec.autolen import _candidates, auto_max_seq_len

CFG = SasRecConfig(num_items=50, max_seq_len=1, d_model=16, num_heads=1, num_layers=1, arch="sasrec")
HISTORY = [5, 30, 120, 260, 40, 7, 300]


def test_candidates_end_with_the_longest_history():
    assert _candidates(300, None) == [50, 100, 200, 300]
    assert _candidates(30, None) == [30]
    assert _candidates(260, (100, 400)) == [100, 260]


def test_cpu_without_budget_returns_whole_history():
    length, report = auto_max_seq_len(CFG, HISTORY, batch_size=4, device="cpu")
    assert length == 300 and report == []


def test_time_budget_picks_longest_length_that_fits():
    length, report = auto_max_seq_len(CFG, HISTORY, batch_size=4, device="cpu", step_ms_budget=1e9, verbose=False)
    assert length == 300
    assert [r["max_seq_len"] for r in report] == [50, 100, 200, 300]
    assert all(r["status"] == "ok" for r in report)
    # worst case = the 4 longest histories, truncated to the candidate length
    assert report[0]["tokens"] == 3 * 50 + 40 and report[-1]["tokens"] == 300 + 260 + 120 + 40


def test_impossible_budget_falls_back_to_shortest_candidate():
    torch.manual_seed(0)
    length, report = auto_max_seq_len(CFG, HISTORY, batch_size=4, device="cpu", step_ms_budget=1e-6, verbose=False)
    assert length == 50
    assert report[0]["status"] == "over time budget" and len(report) == 1


def test_train_cli_accepts_auto(tmp_path):
    from jagged_sasrec.train import main

    out = main(
        ["--dataset", "synthetic", "--max-seq-len", "auto", "--step-ms-budget", "1e9", "--d-model", "16",
         "--num-heads", "1", "--num-layers", "1", "--epochs", "1", "--device", "cpu", "--num-workers", "0",
         "--out-dir", str(tmp_path)]
    )  # fmt: skip
    assert out["config"]["max_seq_len"] >= 50
