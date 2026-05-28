# Results preview — CRISP (selected, honest)

From a **1,776-configuration** local CPU sweep (10 methods × {assoc_recall, text_facts,
updates} × 4 budgets × 4 loads × 3 seeds, plus κ/T ablations and noise/distractor/paraphrase
diagnostics). `recall@1` = identification against the stored value vocabulary;
`mean_cosine` = raw reconstruction fidelity.

## 1. Coverage at a sub-linear budget
At 10% of the store-everything budget, $N=2048$ facts:

| method | recall@1 | note |
|---|---|---|
| oracle (store all) | 1.00 | upper bound |
| **CRISP** | **0.997** | fidelity cosine ≈ 0.38 |
| sliding window / reservoir / vector retrieval / summary / random | ~0.10 | ≈ budget fraction |
| dense superposition | 0.06 | collapses under load |

CRISP identifies most facts from a bank ~10× smaller than storing them, where subset memories
can only keep the budget fraction. (`figures/main_performance.png`, `figures/budget_phase.png`)

## 2. Updates and contradictions
Updates task (latest value should win):

| method | update_accuracy | stale_suppression |
|---|---|---|
| oracle | 1.00 | 1.00 |
| **CRISP (destructive)** | **0.66** | 0.99 |
| subset baselines | ~0.55 | ~1.00 |
| **CRISP (append-only)** | **0.15** | 0.57 |

Destructive editing is essential; append-only collapses. (`figures/updates.png`)

## 3. The decoder is a mixed result (stated plainly)
- Clean recall: iterative cancellation ≈ neutral vs 1-shot (gap ~0.001).
- Key-noise (σ=0.2): cancellation **helps a lot** (0.48 vs 0.00).
- Heavy distractors (×4): cancellation **hurts** (0.57 vs 0.69 for 1-shot).
(`figures/ablation_honest.png`)

## 4. Cost
CRISP uses a fixed sub-linear bank; the AMP decoder costs more per query than 1-shot/subset
lookups. (`figures/runtime_memory.png`)

## 5. Phase 2 — realism stress-tests (LLM-like, local)
A further 1,020-run layer with more LLM-like tasks (delayed recall, multi-hop, a conversation
timeline with contradictions, paraphrased queries, noisy entity names):
- **Delay:** holds recall across long delays (addressing is recency-immune); sliding-window
  collapses once facts are evicted.
- **Conversation updates:** leads update-accuracy (**0.61**) on a stream with mid-conversation
  contradictions + distractors — destructive updates carry over to realistic text.
- **Paraphrased queries:** the directory-based decoder recovers values (0.50) where the 1-shot
  decoder fails (0.00).
- **Honest limitation:** under **noisy entity names** (typo'd query keys), CRISP collapses
  (1.00→0.28) because it addresses memory by **hashing the key string**; a vector-similarity
  approach stays robust (0.87). CRISP needs **embedding-based addressing** for real text.
  (`figures/noisy_keys.png`, `figures/phase2_llm_tasks.png`)

## 6. CRISP-EA — embedding-based addressing (the v2 upgrade)
The Phase-2 limitation (recall collapses under typo'd/paraphrased key strings, because v1
addresses cells by hashing the key string) is **mitigated** by **CRISP-EA**, which picks cells
by the **key embedding** (top-κ nearest seeded anchors; budget unchanged):
- Noisy-key recall roughly **doubles** over v1 (e.g., 0.27→0.53 at 10% noise, 0.26→0.43 at 25%)
  — but a dense-superposition baseline is still more key-noise-robust (0.87 / 0.79). **Partial fix.**
- **Updates kept** (0.49 ≥ v1 0.41) and **clean exact recall kept** (1.000); no extra false
  positives at this synthetic scale; ~+50% write cost. (`figures/v1_vs_v2_noisy_keys.png`,
  `figures/exact_vs_noisy_tradeoff.png`, `figures/ea_architecture.png`)

## 7. Real-text validation (value decoder + realistic facts)
On a realistic text-fact benchmark with **exact text-answer decoding** (a value codebook):
- **CRISP ≫ vector retrieval at fixed budget** (overall exact-answer accuracy 0.79 vs 0.24; at
  10% budget 0.75 vs 0.05) and **wins decisively on updates/stale** (update-accuracy 0.98 vs
  0.35; stale 0.00 vs 0.01). Exact-answer decoding **works** (≈ the identification rate).
- **Honest reframe:** when entity keys are **normalized/resolved** (alias tables — the common
  case), plain **CRISP-v1 (hash) ≥ CRISP-EA** on *every* query type; **CRISP-EA's embedding
  addressing helps only for raw, unresolved noisy keys**. So CRISP is a **family**: v1 the
  default for resolved keys, EA for raw noisy keys.
  (`figures/real_text_per_query_type.png`, `figures/real_text_exact_accuracy.png`)

## Bottom line
**CRISP is a fixed-budget, update-aware external fact memory that *complements* retrieval** — it
beats vector retrieval at low budget and on updates/stale, with a working exact-answer decoder.
Addressing (**hash/v1** for normalized keys, **embedding/EA** for raw noisy keys) is a situational
choice. It is **not** a solved LLM-memory system: a stronger (semantic) embedder, larger scale,
and a real long-context benchmark remain needed. See `docs/llm_memory_readiness.md`,
`docs/real_text_results.md`.

*Negative experiment (reported honestly):* we also tested **PM-CRISP**, a Perona–Malik
diffusion-addressing extension meant to close the remaining noise/collision gap. It **did not
help** — worse than CRISP-EA on both axes (the key embeddings lack the density-gap structure the
diffusion needs). Within the CRISP family, embedding addressing (EA) is the better of the two
noisy-key variants tested; the gap to dense VSA on raw noisy keys is still open.
(`figures/collision_tradeoff.png`, `docs/crisp_x_results.md`.)
