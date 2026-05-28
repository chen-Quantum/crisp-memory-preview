# CRISP: Fixed-Budget Memory for Update-Aware Fact Recall

CRISP is a small research prototype for storing and updating many text-like facts under a fixed memory budget. It uses sparse superposition and destructive updates to keep more facts available than simple retrieval-only baselines in low-budget settings.

![](figures/method_summary_card.png)

## Why a fixed-budget memory

A vector store grows linearly with the number of facts: one entry per fact, retrieved by similarity. When the budget is much smaller than the number of facts you want available, retrieval simply forgets most of them. CRISP takes a different route. It places every fact into a shared bank of $M$ cells with $M \ll N$, binding each (key, value) pair by circular convolution and spreading it across $\kappa$ cells. A query unbinds the same $\kappa$ cells and decodes the result through a value codebook to recover an exact text answer.

Updates are destructive: writing a new value for an existing key subtracts the previous binding and adds the new one, so the latest value dominates and the old one cancels at every cell it touches. This is what gives CRISP its cleanest behaviour on contradicting facts.

## What the real-text validation shows

The benchmark has 109 canonical facts plus 33 alias links, 254 queries across eight types, and 20,574 per-query rows over nine methods, three budget ratios, and three seeds. The text embedder is a char-n-gram hashing pipeline, lexical rather than semantic, which puts the oracle ceiling at 0.82.

Across all queries, CRISP-v1 reaches 0.79 exact-answer accuracy against 0.24 for vector retrieval, 0.60 for dense superposition, and 0.82 for the oracle. The gap is largest at small budget: at 10% of the per-fact budget, CRISP still holds 0.75 while retrieval drops to 0.05.

![](figures/real_text_exact_accuracy.png)

On updates and contradictions CRISP wins decisively. Update accuracy is 0.98 for both CRISP variants against 0.35 for retrieval, with a stale-answer rate near zero. Dense superposition cannot suppress prior values (stale rate 0.51) because it has no destructive write.

The per-query-type view is the part that changed our framing. Because the benchmark resolves queries to a canonical key before lookup, hash addressing (CRISP-v1) is at least as accurate as embedding addressing (CRISP-EA) on every type, including typo, alias, and paraphrase. Embedding addressing earns its keep only when the input keys are raw and unresolved; with a normalisation layer in front, hashing addresses the key exactly while embedding only adds collision noise.

![](figures/real_text_per_query_type.png)

`RESULTS_PREVIEW.md` and `docs/real_text_results.md` carry the full account, including per-budget tables and the negative PM-CRISP (Perona–Malik diffusion addressing) experiment.

## Reproducing the preview

```bash
pip install -r requirements.txt
python experiments/run_preview.py
```

This runs CRISP-v1, CRISP-EA, vector retrieval and the oracle on the included benchmark at two budgets in a few seconds, prints a per-query-type summary, and writes a small CSV and one figure. The full sweep is `python experiments/run_real_text.py` (about 30 s, resumable); `python experiments/make_public_figures.py` rebuilds the polished figures from the per-query CSV.

The dependencies are NumPy, SciPy, matplotlib, scikit-learn and pandas. CPU only, deterministic seeds, no paid APIs and no model downloads.

## Scope and limitations

CRISP is not a full LLM memory system; it is a controlled prototype for external fact memory. The text embedder is a char-n-gram hashing + random-projection placeholder, which is lexical and caps absolute accuracy under the oracle (0.82); character-disjoint aliases such as *NYU* and *New York University* need an explicit alias link. The scale is small ($d = 256$, around 140 facts, CPU only), and the headline coverage advantage may shrink under real correlated text embeddings. The iterative interference-cancellation decoder is only marginally useful on clean recall, and the dependable component is the sparse-superposition encoding with destructive updates rather than the fancy decoder. An earlier physics-inspired addressing variant, PM-CRISP, was tested and did not work; the writeup is in `docs/crisp_x_results.md`. The remaining open questions are integration with a real LLM, a semantic embedder, and a long-context fact-tracking benchmark.

## Paper

`paper/mini_paper.pdf` is 13 pages and self-contained: method, baselines, the real-text validation, and the negative PM-CRISP experiment. The `.tex` and `.md` sources are included.

## Repository

`src/crisp/` is the implementation; `experiments/` contains the runner scripts, with `run_preview.py` as the fast reproduction. `data/` holds the benchmark JSONL, `results/processed/` the aggregated CSVs that back the figures, `figures/` and `paper/` are self-explanatory, and `docs/` collects the full research narrative.

## Status

Public research preview, May 2026. Not peer-reviewed. Issues and questions welcome.
