# CRISP

**A fixed-budget, update-aware external fact memory that complements retrieval.**

CRISP stores many facts in a small, fixed-budget memory bank using sparse
superposition and destructive updates, and decodes exact text answers through
a value codebook. Validated on a controlled real-text benchmark with honest
positive and negative results.

> CRISP is a research preview. It is not a product, not a solved LLM-memory
> system, not a KV-cache replacement, and not a state-of-the-art claim.

![Method summary](figures/method_summary_card.png)

## What is CRISP?

CRISP (*Cancellation-based Recall In Sparse suPerposition*) is a fixed-budget
key→value memory. Each fact's `(key, value)` is bound with circular convolution
and **spread over κ of M cells** of a memory bank with `M ≪ N` (sparse
superposition). Retrieval unbinds the query from its `κ` cells and decodes the
result through a value codebook. Updates are **destructive**: the latest value
dominates and stale values cancel.

CRISP is a *family*. Its cell-addressing is **situational**:

- **CRISP-v1 (hash)** — the better default when keys are normalized/resolved.
- **CRISP-EA (embedding)** — useful for raw, unresolved noisy keys.

The robust, addressing-independent contribution is **fixed-budget coverage and
destructive updates**.

![Concept diagram](figures/concept_diagram.png)

See [`METHOD_OVERVIEW.md`](METHOD_OVERVIEW.md) for a short technical sketch
and [`paper/mini_paper.pdf`](paper/mini_paper.pdf) for the full method,
experiments, and discussion.

## What problem does it test?

External memory for LLM-like systems: store many facts under a tight memory
budget, handle updates and contradictions, and decode exact text answers — all
with less memory than a per-fact store and cleaner handling of changes than
vector retrieval.

## Main results

A controlled real-text benchmark (109 canonical facts + 33 aliases, 254 queries
across 8 query types, 20,574 per-query rows over 9 methods × 3 budget ratios ×
3 seeds, weak local char-n-gram embedder).

**1. Exact-answer accuracy across all queries:**

![Exact-answer accuracy on real-text facts](figures/real_text_exact_accuracy.png)

**2. Memory-budget tradeoff — CRISP is sub-linear, retrieval is not:**

![Budget tradeoff](figures/real_text_budget.png)

**3. Per-query-type accuracy (the honest situational-addressing result):**

![Per-query-type](figures/real_text_per_query_type.png)

Headline numbers (per-query means, from `results/processed/real_text_perquery.csv`):

| metric                                      | CRISP-v1 | CRISP-EA | vector retrieval | oracle |
|---|---|---|---|---|
| overall exact-answer accuracy               | **0.79** | 0.64     | 0.24             | 0.82   |
| exact-answer accuracy at 10 % budget        | **0.75** | 0.65     | 0.05             | 0.82   |
| update accuracy                             | **0.98** | **0.98** | 0.35             | 1.00   |
| stale-answer rate (lower is better)         | 0.02     | **0.00** | 0.01             | 0.00   |
| wrong-entity collision rate (lower better)  | **0.20** | 0.36     | 0.76             | 0.19   |

Full account in [`RESULTS_PREVIEW.md`](RESULTS_PREVIEW.md) and
[`docs/real_text_results.md`](docs/real_text_results.md).

## Reproduce a small preview run

```bash
pip install -r requirements.txt
python experiments/run_preview.py
```

Runs CRISP-v1, CRISP-EA, vector retrieval and oracle on the included real-text
benchmark at two budgets in a few seconds. Writes
`results/processed/preview_summary.csv`, `figures/preview_exact_accuracy.png`,
and prints a summary including the per-query-type table.

To rebuild the polished public figures from the per-query CSV:

```bash
python experiments/make_public_figures.py
```

The full sweep (all 9 methods × 3 budgets × 3 seeds × 8 query types) is
`python experiments/run_real_text.py` (~30 s on CPU; resumable).

Pure NumPy / SciPy / matplotlib / scikit-learn / pandas. CPU only. Deterministic
seeds. No paid APIs and no model downloads.

## What this is not

- Not a solved LLM-memory system.
- Not a KV-cache replacement.
- Not state-of-the-art.
- Not a product.
- Not a quantum or "first-ever" claim.
- Not yet tested on a real long-context LLM benchmark or with a semantic
  embedder — those remain future work.

## Limitations

A few honest ones (the full list is in [`LIMITATIONS.md`](LIMITATIONS.md)):

- The local text embedder is a char-n-gram hashing + random-projection
  placeholder — lexical only, not semantic. It caps the oracle ceiling at
  ≈ 0.82, and character-disjoint aliases (e.g. "NYU" ↔ "New York University")
  only resolve via the explicit alias map.
- Results are controlled-scale (`d = 256`, ~140 facts, CPU). The headline
  coverage advantage may shrink on real correlated text embeddings.
- The iterative interference-cancellation decoder is **marginal on clean
  recall**; it helps under key noise and can hurt under heavy distractors.
  CRISP's value is the sparse-coverage encoding and the destructive-update
  algebra, not the fancy decoder.
- An earlier physics-inspired addressing variant (PM-CRISP, Perona–Malik
  diffusion) was tested and **failed** — reported as a documented negative
  experiment in [`docs/crisp_x_results.md`](docs/crisp_x_results.md).

## Paper

[`paper/mini_paper.pdf`](paper/mini_paper.pdf) — 13 pages, self-contained.
Method, baselines, real-text validation, limitations, and the PM-CRISP
negative experiment. The `.tex` and `.md` sources are also included for
reproducibility.

## Repository layout

```
README.md                   this file
METHOD_OVERVIEW.md          short technical sketch
RESULTS_PREVIEW.md          selected figures and numbers (honest)
LIMITATIONS.md              honest scope and known weaknesses
IP_NOTICE.md                license / notice
RELEASE_CHECKLIST.md        pre-release checklist
requirements.txt            pip dependencies (numpy, scipy, matplotlib, sklearn, pandas)
src/crisp/                  the implementation (method, baselines, data, metrics, ...)
experiments/                run_preview, run_real_text, run_sweep, ...
data/                       the real-text fact / query benchmark (JSONL)
results/processed/          aggregate CSV summaries (the source of the figures)
figures/                    the polished public figures
paper/                      mini_paper.pdf + .md + .tex
docs/                       full research narrative (literature scan, method
                            blueprint, results report, real-text results,
                            limitations, llm_memory_readiness, ...)
```

## Status

Public research preview, May 2026. Not peer-reviewed. If you cite or build on
CRISP, please link this repository and the mini-paper. See [`IP_NOTICE.md`](IP_NOTICE.md).

For questions or collaboration, please open an issue.
