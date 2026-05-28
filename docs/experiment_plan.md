# Experiment plan

*Goal: test whether CRISP is genuinely useful as an LLM-like memory mechanism — storing,
compressing, updating, forgetting, and retrieving many facts under a fixed budget — not just
a toy. All local, pure-NumPy core, no paid APIs, no private data, deterministic seeds,
resumable.*

## Embedding / text layer (local, no model download)
- **Synthetic vectors:** random unit vectors in $\mathbb R^d$ (default $d=256$).
- **Text facts:** templated sentences (e.g. *"The capital of Zorblax is Quintar."*); keys and
  queries embedded with **sklearn `HashingVectorizer`(char 3–5-grams) → fixed Gaussian random
  projection → L2-normalize** to $\mathbb R^d$. Shared char-grams make paraphrases land near
  each other → a genuine (if simple) paraphrase-robustness test with **no torch / no API**.
- (Optional, if ever available: a small sentence embedder as an extra `embed=` setting. Not required.)

## Tasks
- **T1 assoc_recall** — $N$ random (key,value) unit pairs; query each key. Core phase-transition task.
- **T2 text_facts** — templated text facts; subject=key, object=value; exact-key query. LLM-like.
- **T3 paraphrase** — T2 but queries are paraphrased keys (synonym/word-order templates). Robustness.
- **T4 updates** — streams where keys are overwritten 1–k times; query the *latest* value.
  Measures update accuracy + **stale-memory suppression**.
- **T5 distractors** — target facts + many distractor facts sharing structure; query targets.
  (Distractor ratio is also a sweep knob inside T1/T2.)
- *Optional* **T6 multi-hop** — A→B, B→C; query A expecting C via two retrievals. Marked feasibility-dependent.

## Methods (10; no strawmen)
1. **oracle** — store all pairs exactly (upper bound; unbounded memory).
2. **crisp_amp** — full CRISP (sparse superposition + iterative cancellation + destructive updates).
3. **crisp_1shot** — CRISP without cancellation (1-shot unbind). *ablation: decoder.*
4. **crisp_no_update** — CRISP, but updates are appended (no destructive write). *ablation: update algebra.*
5. **dense_vsa** — single dense superposition vector (budget-dim), unbind retrieval.
6. **sliding_window** — keep last $B$ exact pairs (recency eviction).
7. **reservoir** — reservoir-sampling keep $B$ exact pairs.
8. **vector_retrieval** — keep $B$ exact pairs, cosine top-1 (ANN-style store).
9. **summary_memory** — $B$ prototype slots; online-merge nearest pairs (naive summarization).
10. **random_memory** — keep random $B$, random eviction.
- *(heavy-hitter/H2O-style is added as a subset-eviction variant where query frequency is observable.)*

All non-oracle methods are given the **same float budget** $F$ (compared fairly).

## Sweep grid (≈1000–1700 rows)
**Main:** tasks {T1, T2, T4} × budget_ratio {0.05, 0.10, 0.25, 0.50}·($2dN$) × load $N$ {256, 512, 1024, 2048} × methods(10) × seeds{0,1,2}
→ 3 × 4 × 4 × 10 × 3 = **1440 rows**.
**Robustness:** T3 paraphrase + {key-noise σ ∈ 0,0.1,0.2} + {distractor ratio 0,1,4} × budget{0.1,0.25} × methods(subset of 6 relevant) × seeds{0,1,2}.
**Ablation:** κ ∈ {2,3,4,6}, T (decoder rounds) ∈ {0,1,2,4,8} × load{1024} × {crisp_amp, crisp_1shot} × seeds{0,1,2}.
Keep $d=256$, $N\le2048$ so the whole sweep runs in minutes on CPU. Resumable (skip rows already present in CSV).

## Metrics (per row)
- **recall@1** (nearest-correct), **mean cosine** to true value.
- **stale_suppression** = 1 − leakage of overwritten values (T4).
- **update_accuracy** = fraction of queries returning the latest value (T4).
- **interference_rate** = fraction of errors attributable to crosstalk (wrong-but-stored value).
- **compression_ratio** = $2dN / F$.
- **write_time, query_time** (s), **mem_bytes**.
- **load** $\rho = N\kappa/M$ (CRISP), and budget_ratio.

## Outputs
- `results/raw/<task>.csv` (one row per config×method×seed; appended, resumable).
- `results/processed/summary.csv` (aggregated mean±std over seeds), `results/run_summary.json` (counts, failures, wall-clock).
- `results/figures/*.png` (internal full-detail), later `public_release/figures/*.png` (polished).

## Success / falsification (pre-registered)
- **H1** CRISP recall–vs–load knee higher than dense_vsa at equal $F$.
- **H2 (core)** crisp_amp > crisp_1shot; gap grows with load. **If H2 fails → method's core is dead.**
- **H3** crossover: high load + fixed $F$ → crisp_amp mean-recall > subset methods; low load → subset wins.
- **H4** T4: crisp_amp update_accuracy & stale_suppression > crisp_no_update and > summary_memory.
- **H5** graceful degradation under noise/distractors; cancellation helps most.
- **Revision rule:** if H2 fails, make **exactly one** revision (discrete value-codebook peeling, or retune κ,M to the decodable side) and retest. If still failing, report negative honestly and lead with the H4 (update/forgetting algebra) story. **No endless tuning.**
