# Contributing

Thanks for helping out! A few guidelines:

1. **Set up:** `pip install -e ".[dev,bench]"`. Add `flash-attn` too if you have an Ampere-or-newer GPU.
2. **Test:** `pytest -q`. On a CUDA machine this also runs the `flash_attn` and `torch_nested` backend tests, which are skipped on CPU.
3. **Lint:** `ruff check . && ruff format --check .`
4. **Correctness first:** any new attention backend or model change must keep `tests/test_attention.py` passing, along with the jagged-vs-vanilla equivalence test in `tests/test_model.py`.
5. **Benchmark results:** run `benchmarks/kaggle_benchmark.py` (or the Kaggle notebook). Open a PR that adds `summary.md` to the README's *Results* section, together with the GPU model, PyTorch version and the exact command you used.
