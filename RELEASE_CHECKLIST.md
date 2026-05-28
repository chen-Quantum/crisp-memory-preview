# Release checklist

Used before publishing this bundle; kept as a short record of what was checked.

- No third-party assistant or tooling names in any tracked file.
- No credentials and no absolute local paths in any tracked file.
- No private data: the embedder is a local sklearn pipeline and the benchmark data is synthetic.
- Reported numbers match what the experiment scripts produce; metrics are defined in the paper and `docs/`.
- Reproduction works from a clean checkout (`pip install -r requirements.txt && python experiments/run_preview.py`).
- Figures match the reported numbers and use honest axes.
