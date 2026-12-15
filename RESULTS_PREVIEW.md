# Results

> **Archived evaluation.** This report used 47 outdated labels and process-dependent hash addresses. The earlier oracle result reflects the label mismatch. See the [current evaluation](README.md#reproduce-the-broader-evaluation) before using these numbers.

Numbers reported here come from `results/processed/real_text_perquery.csv` (one row per query) and are reproduced by `experiments/make_public_figures.py`.

## Real-text validation

The benchmark has 109 canonical facts and 33 alias links, with 254 queries across eight types (exact, typo, alias, paraphrase, update, stale, similar entity, budget pressure). Nine methods are evaluated at three budget ratios and three seeds, for 20,574 per-query rows. The text embedder is a char-n-gram hashing + random projection placeholder; it is lexical only, which caps the oracle ceiling at 0.82.

Across all queries the overall exact-answer accuracy is 0.79 for CRISP-v1, 0.64 for CRISP-EA, 0.60 for dense superposition, 0.24 for vector retrieval and 0.82 for the oracle. The gap widens at small budget: at 10% of the per-fact budget CRISP-v1 still holds 0.75 while vector retrieval drops to 0.05; CRISP plateaus near 0.81 by 25%, retrieval needs the full 50% to reach 0.47.

![](figures/real_text_exact_accuracy.png)

On the updates task, where a key's value is overwritten and a later query asks for the new value, CRISP-v1 and CRISP-EA both reach 0.98 against 0.35 for vector retrieval. The corresponding stale-answer rate (mean over the `stale` and `update` rows) is 0.02 for CRISP-v1, 0.00 for CRISP-EA, 0.01 for vector retrieval, and 0.51 for dense superposition. Dense VSA cannot suppress prior values because it has no destructive write.

![](figures/real_text_updates.png)

The per-query-type view is the part that changed our framing. With queries resolved to a canonical key before addressing, CRISP-v1 (hash) is at least as accurate as CRISP-EA (embedding) on every type, including typo, alias and paraphrase. Embedding addressing helps on raw unresolved keys (the original Phase-2 setting); once a normalisation layer maps inputs to the canonical key, hashing addresses them exactly and embedding only adds collision noise.

![](figures/real_text_per_query_type.png)

On similar-entity collisions CRISP-v1 is also the better practical choice: a wrong-entity collision rate of 0.20 against 0.36 for EA, 0.32 for dense VSA, and 0.76 for vector retrieval, with the oracle at 0.19.

![](figures/collision_tradeoff.png)

## CRISP and retrieval together

CRISP and vector retrieval are complementary. CRISP is a fixed-budget fact memory and is well-suited to settings where the number of facts you want available exceeds the budget you can spend on one-entry-per-fact storage. Vector retrieval is general-purpose similarity search and dominates when budget is plentiful. The largest gaps between the two on this benchmark appear on update and stale (0.98 vs 0.35) and at low budget (0.75 vs 0.05).

![](figures/real_text_ea_vs_vector.png)

## A negative experiment: PM-CRISP

We tested an addressing variant that picks cells by anisotropic-diffusion-style query canonicalisation (Perona–Malik on the key embedding). It did not work. Noisy-key recall stayed below CRISP-EA at every noise level, the wrong-entity collision rate was the worst in the family, and the per-iteration ablation was non-monotonic at the scales we could run. Embeddings of near-random entity names have no density-gap structure for the diffusion to exploit. PM-CRISP is documented as an honest null in `docs/crisp_x_results.md`.

## What the numbers do not claim

The result is reported under a weak local embedder; absolute numbers will shift under a stronger semantic encoder. The benchmark is at controlled scale ($d = 256$, around 140 facts). The iterative interference-cancellation decoder is only marginally useful on clean recall; what survives those caveats is the sparse-superposition encoding and the destructive-update algebra. Addressing is a tunable that depends on whether keys arrive normalised.
