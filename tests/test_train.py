from jagged_sasrec.train import main


def test_training_learns_synthetic_task(tmp_path):
    res = main(
        [
            "--dataset",
            "synthetic",
            "--device",
            "cpu",
            "--epochs",
            "6",
            "--eval-every",
            "3",
            "--max-seq-len",
            "50",
            "--d-model",
            "32",
            "--num-workers",
            "0",
            "--max-tokens",
            "4096",
            "--out-dir",
            str(tmp_path),
            "--seed",
            "0",
        ]
    )
    # 500 items: random ranking gives HR@10 ~= 0.02
    assert res["test"]["hr@10"] > 0.3, res["test"]
    assert (tmp_path / "best.pt").exists() and (tmp_path / "results.json").exists()


def test_training_reports_all_metrics(tmp_path):
    res = main(
        [
            "--dataset",
            "synthetic",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--eval-every",
            "1",
            "--arch",
            "sasrec",
            "--max-seq-len",
            "50",
            "--d-model",
            "16",
            "--num-workers",
            "0",
            "--holdout",
            "2",
            "--out-dir",
            str(tmp_path),
        ]
    )
    for key in ("hr@10", "recall@10", "precision@10", "ndcg@10", "map@10", "mrr", "auc", "coverage@10"):
        assert key in res["test"]
