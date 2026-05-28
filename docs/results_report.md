# Results report — CRISP

*Controlled evidence from a local CPU sweep. Honest: includes where CRISP loses and where
its most novel component underperforms. Not "state of the art", not "first ever".*

## Main claim (the only thing this report supports)
**CRISP tests a sparse-superposition, fixed-budget key→value memory with destructive updates,
and shows strong coverage and stale-memory suppression under controlled load.** That is the
whole claim. Explicitly **not** claimed: that iterative cancellation "solves" memory (it is
marginal — see H2); that identification equals exact reconstruction (fidelity ≈ 0.38); that
this is an LLM-memory solution (no real LLM/text-benchmark integration yet — see
`llm_memory_readiness.md`); any state-of-the-art or "memory is solved" claim. The strongest
evidence is the **sparse-coverage encoding** and the **destructive-update algebra**; the
weakest is the **cancellation decoder**.

## Runs
- **1776 rows, 0 failures.** `main.csv` 1440 rows (1543 s), `ablation.csv` 120 rows (95 s),
  `diagnostics.csv` 216 rows (250 s). Total wall-clock ≈ 31 min, single CPU, $d=256$.
- 10 methods × {assoc_recall, text_facts, updates} × budget∈{.05,.1,.25,.5} × N∈{256,512,1024,2048} × 3 seeds, plus ablation (κ,T) and diagnostics (paraphrase/noise/distractors). Deterministic, resumable.

## Headline results (honest framing)
`recall@1` = **identification** of the correct value against the stored value vocabulary
(easy in high-$d$ because random vectors are near-orthogonal); `mean_cosine` = raw
reconstruction **fidelity** (the honest quality of the recovered vector).

**1. Sparse superposition covers many facts at a sub-linear budget (strong, real).**
assoc_recall, budget = 10% of store-all, $N=2048$:

| method | recall@1 | mean_cosine |
|---|---|---|
| oracle (store-all) | 1.000 | 1.000 |
| **CRISP** | **0.997** | 0.38 |
| sliding window / reservoir / vector retrieval / summary / random | 0.100 | 0.10–0.27 |
| dense VSA (single superposition) | 0.059 | 0.12 |

At a fixed 10% budget CRISP **identifies ~99.7%** of facts vs **~10%** for subset/eviction
(which can only keep ≈budget·N pairs) and **5.9%** for dense superposition (all $N$ collide in
one vector). This is the core thesis confirmed: *approximate recall of many beats exact recall
of few* at sub-linear memory. **Caveat:** fidelity is modest (cosine ≈ 0.38) — CRISP returns a
noisy vector good enough to *identify* the value in a vocabulary, not to reconstruct it exactly.

**2. Destructive updates handle contradictions/forgetting (real).** updates task, mean over N/budget:

| method | update_accuracy | stale_suppression |
|---|---|---|
| oracle | 1.000 | 1.000 |
| **CRISP (destructive)** | **0.658** | 0.992 |
| CRISP-1shot | 0.595 | 0.991 |
| subset baselines | 0.549 | ~1.000 |
| **CRISP-NoUpdate (append)** | **0.152** | 0.565 |
| dense VSA | 0.000 | 0.808 |

Destructive bank editing is **essential**: append-only CRISP collapses (0.152 / 0.565). CRISP
beats every baseline on update_accuracy, confirming the update/forgetting algebra (H4).

## Hypotheses (pre-registered)
- **H1 — PASS.** CRISP ≫ dense VSA at load (0.997 vs 0.059 at $N$=2048, 10% budget; ~17×).
- **H2 — WEAK / honest-negative for clean recall.** crisp_amp vs crisp_1shot recall@1 gaps are
  tiny (+0.000 to +0.0016 at ρ≈15) and AMP slightly *lowers* fidelity here (cosine 0.375 vs
  0.392). The iterative cancellation does **not** help clean identification — 1-shot is already
  near-ceiling in high-$d$. **Revision applied (exactly one):** T=4→T=2 + Onsager term + EMA
  damping to stop divergence at ρ>1; this stabilized AMP but did not turn H2 strongly positive.
  Cancellation's value appears **only under key-noise** (see H5) and it can **hurt** under heavy
  distractors. We report this plainly and do **not** headline the decoder.
- **H3 — no crossover within range.** CRISP wins at all tested budgets because subset recall is
  capped at ≈budget_ratio (≤0.5 here) while CRISP covers all $N$. A true crossover needs budget
  > #facts (store-all regime), which is outside the sweep; we say so rather than imply universal dominance.
- **H4 — PASS.** Destructive updates (above).
- **H5 — nuanced.** Key-noise σ=0.2: crisp_amp 0.476 vs crisp_1shot 0.000 — **cancellation is
  essential under noise**. Distractors ×4: crisp_1shot 0.689 > crisp_amp 0.567 — **cancellation
  hurts** when distractor mass dominates (AMP amplifies it). Paraphrase queries: graceful, small
  cancellation gain (~+0.05).

## Best / worst cases
- **Best for CRISP:** high load + small budget + identification metric + clean keys → ~17× over
  dense VSA, ~10× over subset; plus update handling.
- **Worst for CRISP:** exact-reconstruction need (fidelity ≈ 0.38), heavy distractor mass
  (cancellation backfires), and the regime where you can simply store everything (subset ties at budget≥N).

## Did the central idea survive?
- The **memory object** (sparse superposition + key directory + destructive updates) is a
  genuine, useful sub-linear memory: it survives (H1, H4, coverage win).
- The **most novel-sounding component** (iterative interference cancellation) is **largely
  marginal for clean recall** and only helps under noise (H2 weak). Honest conclusion: CRISP's
  value is the *sparse-coverage encoding + update algebra*, not the fancy decoder. We lead with that.

## Phase 2 — realism / LLM-like stress tests (1,020 rows, 0 failures, ~1 min)
Five more LLM-like tasks (local char-n-gram embedder, no API): delayed_recall, multihop,
conversation_timeline, noisy_entity_names, paraphrase. Honest outcomes:
- **delayed_recall (CRISP wins):** CRISP holds recall@1 = 1.000 across delays {0,16,64,256}
  (hash addressing is recency-immune); sliding_window collapses to 0 once facts are evicted.
- **conversation_timeline / updates (CRISP wins):** CRISP-AMP leads update_accuracy **0.613**
  (vs CRISP-NoUpdate 0.527, summary 0.571, dense VSA 0.280) on a realistic stream with
  mid-conversation contradictions + distractors. Destructive updates carry over to realistic text.
- **paraphrase (decoder is load-bearing here):** CRISP-AMP **0.495** vs CRISP-1shot **0.000**.
  *Honest nuance:* AMP decodes via the canonical key **directory**, so a perturbed query vector
  doesn't hurt it, whereas 1-shot unbinds the perturbed query and fails. The gain is from
  directory-based decoding, not purely from interference cancellation.
- **multihop:** CRISP is near-perfect at hop-1, so 2-hop holds (≈1.000); error **compounding is
  real for mid-tier methods** (summary 0.35→0.17, reservoir 0.19→0.06) where hop-1 is imperfect.
- **noisy_entity_names — the key honest limitation:** when the *query key string* is perturbed
  (typos/case), **CRISP collapses** (1.000→0.276→0.229→0.156 at noise 0/0.1/0.25/0.5) because it
  addresses cells by **hashing the key string**; **dense VSA stays robust** (0.870→0.474) by
  unbinding with the key **vector**; oracle collapses (exact-id lookup). → CRISP needs
  **embedding-based addressing** for real text (`docs/llm_memory_readiness.md`). (vector_retrieval
  is flat ~0.17 here due to a small-budget confound, not true noise robustness.)

**Net (Phase 2):** strengthens the realistic case on *delay*, *updates*, and *query paraphrase*;
exposes a concrete architectural limitation (*key-string hash addressing*); and refines the
decoder story — marginal on clean recall, but load-bearing under query perturbation.

## Phase 3 — CRISP-EA: embedding-based addressing (774 rows, 0 failures)
The Phase-2 key limitation was hash-by-key-string addressing. **CRISP-EA** replaces it with
**top-κ nearest-anchor addressing on the key embedding** (anchors are seeded/regenerable → the
memory budget is unchanged; v1 is preserved as `addressing="hash"` — selftest 4/4, reproduces v1
exactly). Honest outcomes:
- **EA1 (noisy-key fix — real but PARTIAL):** noisy_entity_names recall@1 roughly **doubles**
  over v1 — noise 0.10: v1 0.27 → EA **0.53**; 0.25: 0.26 → **0.43**; 0.50: 0.14 → **0.25**.
  **But dense VSA stays more robust** (0.87 / 0.79 / 0.47): EA narrows about half the gap, it
  does **not** close it. So the limitation is *mitigated, not cured*.
- **EA2 (updates kept):** conversation_timeline update_accuracy EA **0.49** ≥ v1 0.41 (no regression).
- **EA3 (clean coverage kept):** assoc_recall exact recall EA **1.000** = v1; no degradation.
- **EA4 (tradeoff milder than feared, at this scale):** EA did **not** raise the false-positive
  collision rate (0.000 = v1 on clean) — synthetic random names aren't similar enough to collide
  in κ=3 cells; the expected cost would surface with truly similar *real* entity names (untested).
- **EA5 (cost):** write time **+~50%** (O(Md) anchor cosines); query time ≈ v1 (AMP decode dominates).
- **Decision (pre-registered rule):** EA1+EA2+EA3 pass → **CRISP-EA is adopted as the default
  addressing for raw, unresolved noisy keys** (this Phase-3 decision is later *reframed* by the
  real-text validation below: addressing is situational, and CRISP-v1/hash is the better default
  for normalized/resolved keys),
  with the honest caveats that it is a *partial* noise fix (a simpler dense-superposition baseline
  is still more key-noise-robust, though far worse on load and updates), the gain is shown at
  small scale, and the `hybrid` variant underperforms EA on both axes.

## Phase X — CRISP-X (PM-CRISP): an honest NEGATIVE experiment (330 rows, 0 failures)
We tested a **Perona–Malik anisotropic-diffusion** addressing variant (PM-CRISP) to try to close
the noise/collision gap to dense VSA. **It did not work.** PM noisy-key recall is *below* EA at
every noise level (0.21 / 0.29 / 0.10 vs EA 0.55 / 0.50 / 0.27; dense VSA 0.94 / 0.84 / 0.56), and
its false-positive collision rate is the **worst** of the CRISP family (0.80 vs EA 0.49, dense
0.13), at **~4× query cost**. Clean recall (1.000), update accuracy (0.97 = EA) and paraphrase
(0.98 = EA) are unchanged. **Cause:** char-n-gram embeddings of ~random entity names have **no
density-gap cluster structure** for PM to exploit, so diffusion misdirects noisy queries.
Per the pre-registered rule → **CRISP-EA remains the better noisy-key variant** (vs PM-CRISP); PM-CRISP is a documented
negative experiment (v1 & EA intact: selftest 4/4, EA/v1 numbers reproduced). Fair-test caveats
(query-only diffusion; noisy small-$N$ ablation; untested symmetric/aliased/larger-$N$ variants)
are in `crisp_x_results.md` (with `crisp_x_candidate_scan.md`, `crisp_x_decision.md`).

## Real-text validation — value decoder + realistic facts (20,574 rows, 0 failures)
Final pre-publication test: realistic generated facts (people/cities/orgs/projects/aliases/
updates), 254 queries × 8 types, a **value-codebook decoder** producing **exact text answers**
(not just identification), weak/local char-n-gram embedder (labelled), resolved-key pipeline.
- **CRISP ≫ vector retrieval at fixed budget:** overall exact-answer accuracy v1 **0.79** /
  EA 0.64 / dense 0.60 / **VR 0.24** / oracle 0.82; at budget 0.1, v1 0.75 / EA 0.65 / **VR 0.05**.
  CRISP holds all facts; VR drops most → **CRISP complements retrieval**.
- **Updates/stale: CRISP wins decisively** — update_accuracy **0.98** (v1=EA) vs VR 0.35; stale
  rate **0.00** (CRISP) vs VR 0.01. CRISP's clearest, method-independent strength.
- **Exact-answer decoding works:** `exact_answer_accuracy ≈ recall@1` (EA 0.635 vs 0.602; the
  codebook NN even corrects some near-misses). Oracle ceiling 0.82 (weak embedder). No longer identification-only.
- **KEY honest result — reframes the project:** on this *resolved-key* pipeline, **CRISP-v1
  (hash) ≥ CRISP-EA (embedding) on EVERY query type** (typo 0.78 vs 0.57, alias 0.76 vs 0.64,
  exact 0.72 vs 0.52; tied on update/stale). Queries resolve to canonical key-ids, so hash is
  exact while embedding adds collision noise. ⇒ **EA's embedding addressing helps ONLY for raw
  unresolved noisy keys (Phase 2); with a normalization/alias layer (the common case), v1 is
  better.** We therefore **demote "CRISP-EA is THE main method"** to: *CRISP is a family —
  **v1 (hash) is the default for normalized keys**, **EA (embedding) is for raw noisy keys** —
  and the robust shared contribution is **fixed-budget coverage + destructive updates**.*
- Collisions: v1 **0.20** < EA 0.37 < VR 0.76.
- **Decision (Phase 9): MIXED → CRISP is a fixed-budget, update-aware fact memory that
  *complements* retrieval, not replaces it.** Details + caveats in `real_text_results.md`.

## Figures
Internal: `results/figures/{phase_transition,ablation,updates,budget_tradeoff,robustness,runtime_memory,phase2_llm_tasks,delayed_recall,noisy_keys,multihop,v1_vs_v2_noisy_keys,exact_vs_noisy_tradeoff,v2_updates_retained,v2_runtime_memory,ea_architecture,ea_vs_pmx_noisy,collision_tradeoff,pm_mechanism_diagram,pm_failure_mode,real_text_exact_accuracy,real_text_per_query_type,real_text_updates,real_text_budget,real_text_ea_vs_vector}.png`.
Polished public versions + two concept diagrams are produced into `public_release/figures/`.
