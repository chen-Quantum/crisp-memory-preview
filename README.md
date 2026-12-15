# CRISP | Can a memory forget the old answer?

A sprint review moves from Teams to Zoom. Will a small memory recall Zoom as reliably as it would if Zoom had been the only platform on record?

CRISP stores key-value bindings across a shared bank of cells. An update estimates the previous binding, subtracts it and adds the new one. Other facts share those cells, so subtraction can leave a trace of the old answer. This CPU experiment measures the effect on 16 synthetic updates.

## Run the paired experiment

From the repository root, use Python 3.10 or later in a virtual environment.

```bash
python -m pip install -r requirements.txt
python experiments/check_updates.py
python -m unittest discover -s tests -v
```

The command writes `run/paired_updates.csv` by default. Choose another location
with `--out path/to/file.csv`. The regression test compares predictions to the
published reference in `results/processed/`, independent of the new file.

The [runner](experiments/check_updates.py) replays each history three ways. The example below uses the Sprint Review key in the [fixture](data/real_text_facts.jsonl). All three runs ask for its platform after the final event.

| History | Event 115 | Event 123 | Decoded answer at 21 cells, seed 0 |
|---|---|---|---|
| Once | Skip the old value | Write Zoom | Zoom |
| Update | Write Teams | Subtract the estimated binding, then add Zoom | Zoom |
| Add | Write Teams | Add Zoom without subtraction | Teams |

For each target, every other write and update stays in temporal order. The final write time, query, resolved key, cell count and 97 candidate answers stay fixed. Even the once arm can select the old answer from that common vocabulary. Only the target history changes.

| Bank size | Once correct | Update correct | Add correct | Old answer after update | Old answer after add |
|---|---:|---:|---:|---:|---:|
| 21 cells | 45/48 | 46/48 | 24/48 | 2/48 | 23/48 |
| 109 cells | 48/48 | 48/48 | 26/48 | 0/48 | 22/48 |

[All paired answers](results/processed/paired_updates.csv) cover the same 16 keys under three random projections (seeds 0, 1, 2). At 21 cells, once and update both succeed on 44 pairs. Update alone succeeds twice and once alone succeeds once. Both fail on one pair. That one-answer difference provides little evidence that an update improves on a single write. Subtracting the estimate matters much more when compared with simply adding the new binding.

## Reproduce the broader evaluation

| Command | Output | Check |
|---|---|---|
| `python experiments/run_preview.py` | [Current preview](results/processed/preview_current.csv) | Four methods, two budgets, seed 0. The oracle retrieves 254/254 at each budget. |
| `python experiments/run_real_text.py` | [Current sweep](results/processed/real_text_current_summary.csv) | Nine methods, three budgets, three seeds, 20,574 predictions. Sum the correct and query counts before dividing. |

The sweep regenerates per-query rows under `results/raw/real_text_current_v2.csv` and plots under `figures/current/`. It resumes completed configurations from that raw file. Use a fresh checkout for an independent run. No model downloads, external queries or GPU are required. The recorded run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pandas 2.2.3 and matplotlib 3.10.8.

The synthetic data includes 109 writes to 93 distinct keys, 33 alias links and 254 queries. Every query supplies a resolved key ID. CRISP-v1 uses three cells per key, 256-dimensional vectors and four decoder rounds. The cell count is the integer part of twice the number of writes times the budget ratio. The three ratios 0.10, 0.25 and 0.50 give 21, 54 and 109 cells.

**What changed.** All queries run after all writes. In the original fixture, 47 labels still expected an earlier value. The current runners derive each final answer from the write history while leaving both JSONL files intact. This accounts for the earlier oracle score of 207/254. Cell addresses now use deterministic BLAKE2b in place of Python's process-randomized hash. The sweep also varies the projection with the seed and scores top-1 recall using the nearest codebook entry.

**Numerical ties.** Some summary baselines return a vector equally close to multiple answers. Tiny differences in threaded dot products used to flip a subset of decisions. The decoder now selects the first codebook entry within 1e-12 of the largest cosine score. This convention can favor earlier insertions. It changed 94 of 20,574 choices relative to the preceding one-thread run, all in the two summary baselines. None of the CRISP predictions changed. Clean runs using one and nine OpenBLAS threads produced identical decoded answers and summary CSVs. The v2 raw filename keeps the earlier cache separate.

The [original reports](RESULTS_PREVIEW.md), [technical note](paper/mini_paper.pdf) and older CSVs document the earlier protocol. Keep them separate from the current scores. The [original revision](https://github.com/chen-Quantum/crisp-memory-preview/tree/a311ca90746b630c2890703d02b654511f1f25b1) preserves the earlier implementation.

## What the experiment measures

The budget covers the cell array. The implementation retains a growing directory of key and value vectors, a codebook and decoder caches outside that budget. A comparison with a capped retrieval store therefore cannot establish a total-memory advantage. In the paired test the cached decoder uses the supplied key ID and ignores the question vector. It selects from a closed vocabulary. See [limitations](LIMITATIONS.md) and the [implementation](src/crisp/method.py).

This is a runnable research prototype. The technical note has not been peer reviewed.
