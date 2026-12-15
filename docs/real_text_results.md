# Real-text validation results (CRISP family + value decoder)

> **Archived evaluation.** This report used 47 outdated labels and process-dependent hash addresses. The earlier oracle result reflects the label mismatch. See the [current evaluation](../README.md#reproduce-the-broader-evaluation) before using these numbers.

*The last pre-publication validation. Honest, and it changed our framing.*

## Setup
- **142 facts** (109 canonical + 33 alias links), **254 queries** across 8 types (exact, typo,
  alias, paraphrase, update, stale, similar_entity, budget_pressure). **20,574 rows**, 9 methods ×
  3 budget ratios × 3 seeds, 0 failures, ~28 s. v1/EA/PM intact (selftest 4/4).
- **Value decoder (new):** a value codebook maps recovered vectors → nearest value string →
  **exact text answer**. We now report `exact_answer_accuracy`, `stale_answer_rate`,
  `wrong_entity_collision_rate` — not just vector identification.
- **Embedder: weak/local** sklearn char-n-gram + random projection (conservative, no downloads).
  Consequence: lexical only; character-disjoint aliases ("NYU"↔"New York University") are not
  embedding-near and are handled via explicit alias→canonical links.
- **Pipeline note (important):** the harness **resolves alias/typo queries to the canonical
  key-id before addressing** (an alias map). This is realistic, but it means the benchmark tests
  the *memory* (coverage/updates/decoding), **not** EA's raw-unresolved-noisy-string addressing
  (Phase-2's regime).

## Findings (Phase-9 answers, with numbers)
1. **CRISP complements / beats vector retrieval, especially at low budget.** Overall
   exact-answer accuracy: **CRISP-v1 0.79, CRISP-EA 0.64, dense VSA 0.60, vector retrieval 0.24,
   oracle 0.82.** By budget, exact-accuracy: v1 0.75/0.82/0.82, EA 0.65/0.63/0.63, **VR
   0.05/0.20/0.47** (br 0.1/0.25/0.5). CRISP holds all facts (sub-linear) and decodes any of
   them; VR drops most at low budget. VR only nears CRISP at high budget. → **CRISP is a
   fixed-budget memory that complements retrieval.**
2. **Updates / stale: CRISP wins decisively.** update_accuracy **0.98 (v1=EA)** vs VR 0.35;
   stale_answer_rate **0.00 (CRISP)** vs VR 0.01, dense 0.08. Destructive updates work on a
   realistic timeline. This is CRISP's clearest, method-independent strength.
3. **Exact-answer decoding works (for a preview).** The codebook decoder gives
   `exact_answer_accuracy ≈ recall@1` (EA 0.635 vs 0.602 — decoding even *corrects* some
   near-misses). Oracle ceiling 0.82 (capped by the weak lexical embedder). The project no longer
   relies only on vector identification.
4. **KEY HONEST RESULT — on a resolved-key pipeline, CRISP-v1 (hash) ≥ CRISP-EA (embedding) on
   *every* query type:** exact 0.72 vs 0.52, typo 0.78 vs 0.57, alias 0.76 vs 0.64, paraphrase
   0.79 vs 0.61, similar_entity 0.67 vs 0.62 (tied on update/stale ≈ 0.98). Because queries are
   resolved to canonical key-ids, hash addresses them exactly while EA's embedding addressing
   only adds collision noise. → **EA's embedding addressing helps ONLY when keys cannot be
   normalized (raw noisy strings, Phase-2). When a normalization/alias layer exists — the common
   realistic case — plain CRISP-v1 is better. Addressing is a *situational* tunable, not a
   strict upgrade.**
5. **Similar-entity collisions:** v1 **0.20** < EA 0.37 < dense 0.32 < VR 0.76 (v1 best among
   practical methods; oracle 0.19).
6. **Publishable? MIXED → frame CRISP as a fixed-budget, update-aware fact memory that
   *complements* retrieval (not replaces it),** with a working exact-answer decoder. Honest
   caveats: weak embedder caps accuracy; v1≥EA here, so the addressing story is nuanced; small scale.

## What this changes
- **Demote the strong "CRISP-EA is the main method" claim** to: *CRISP is a family; **CRISP-v1
  (hash) is the better default when keys are normalized/resolved**, while **CRISP-EA (embedding)
  is for the raw-unresolved-noisy-key regime** (Phase 2).* The robust, shared contribution is
  **fixed-budget coverage + destructive-update/stale-suppression**, which beats vector retrieval
  at low budget and on updates.
- The exact-answer decoder makes the evaluation credible (text answers, not only identification).
Figures: `public_release/figures/{real_text_exact_accuracy, real_text_per_query_type, real_text_updates, real_text_budget, real_text_ea_vs_vector}.png`.
