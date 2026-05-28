# CRISP-EA — embedding-addressed CRISP (v2 upgrade spec)

*A careful upgrade, not a new project. CRISP-v1 stays intact (default `addressing="hash"`).
CRISP-EA changes ONLY the cell-selection rule; binding, sparse superposition, destructive
updates, decay, and the AMP decoder are unchanged.*

## The problem being fixed
CRISP-v1 selects a fact's κ cells by **hashing the key id string**: `cells = {h_j(keyid)}`.
A typo'd / paraphrased / abbreviated query key string hashes to **unrelated** cells, so recall
collapses (Phase-2: 1.00→0.28 at 10% key-string noise). A real LLM memory cannot depend on
exact key strings.

## The fix: address by the key *embedding*
Maintain a fixed bank of **M anchor vectors** $A\in\mathbb R^{M\times d}$, drawn as seeded random
unit vectors. Anchors are a **deterministic function of a seed** (regenerable, like hash
functions) and are **not counted in the memory budget** — the bank $C$ (M×d) is still the only
stored state, so the budget comparison stays fair.

**Cell selection (embedding mode):** for a key with unit embedding $k$,
$$\mathrm{cells}(k) = \text{top-}\kappa\;\arg\max_m \;\langle A_m, k\rangle .$$
Nearby embeddings (typos, paraphrases, semantically similar keys share char-n-grams under the
local embedder) produce **overlapping** top-κ anchor sets → overlapping cells → graceful
recall. This mirrors why dense VSA was robust in Phase 2 (it used the key *vector*).

**Multi-probe (optional, `n_probe`):** also include the next `n_probe` anchors whose margin to
the κ-th is small, to recover borderline cases.

**Variants (for ablation):**
- `hash` — v1 (string hash). Default; v1 unchanged.
- `embedding` — top-κ anchors by cosine (CRISP-EA, the proposed v2).
- `hybrid` — ⌈κ/2⌉ cells from `hash(keyid)` + ⌊κ/2⌋ from embedding-top-k (stable bucket +
  embedding backup), deduplicated.

At **query time**, embedding/hybrid modes select cells from the **query key embedding**, so a
noisy query string (≈ canonical embedding via shared char-grams) still hits overlapping cells.

## What is preserved
Fixed budget (same M, κ; anchors are free/seeded), sparse superposition, destructive updates,
stale suppression, sub-linear coverage, and the AMP decoder. No memory is added; we do **not**
fix noisy keys by storing everything.

## Expected tradeoff (to measure honestly)
- **Should fix** the noisy-key / paraphrase collapse (nearby keys → overlapping cells).
- **May hurt** exact-key recall and raise a **false-positive collision rate**: two *distinct*
  entities with similar embeddings get overlapping cells → crosstalk. Hash addressing spreads
  distinct keys near-uniformly (low collision); embedding addressing deliberately clusters
  similar keys (the source of both the robustness *and* the collisions).
- **Costs more runtime:** cell selection is $O(Md)$ (anchor cosines) vs $O(\kappa)$ for hashing.

## Complexity
- Write/query cell-selection: embedding $O(Md)$ (+ optional multi-probe sort), hash $O(\kappa)$.
- Bank memory: $O(Md)$ unchanged. Anchors: regenerable from seed (not stored against budget).

## Baselines / methods to compare
crisp_v1 (hash), **crisp_ea (embedding)**, crisp_hybrid, dense_vsa, vector_retrieval,
sliding_window, reservoir, summary_memory, oracle.

## Metrics (add the new ones)
recall@1, mean_cosine, update_accuracy, stale_suppression, **noisy_key_robustness** (recall at
noise / recall at 0), **paraphrase_robustness**, **false_positive_collision_rate** (query returns
a *different* stored entity's value), mem_bytes, query_time, write_time.

## Ablations
addressing ∈ {hash, embedding, hybrid}; top-κ ∈ {2,3,4,6}; multi-probe ∈ {0, small};
with/without destructive updates. (Optional: SimHash/random-projection addressing as an
alternative LSH variant if cheap.)

## Testable hypotheses
- **EA1 (fix):** crisp_ea noisy-key recall ≫ crisp_v1 (collapse removed), approaching dense_vsa.
- **EA2 (updates kept):** crisp_ea update_accuracy ≈ crisp_v1 (no regression).
- **EA3 (coverage kept):** crisp_ea sub-linear coverage on clean assoc_recall ≈ crisp_v1.
- **EA4 (tradeoff):** crisp_ea exact-key recall ≤ crisp_v1 and/or false_positive_collision_rate
  higher (honest cost); quantify; `hybrid` may sit between.
- **EA5 (cost):** crisp_ea query_time > crisp_v1 (O(Md) addressing).

## Decision rule
- If EA1 holds **and** EA2/EA3 don't materially regress → make **CRISP-EA the main public method**.
- If EA1 holds but exact recall/updates regress → present as an **honest tradeoff** (hybrid likely the recommended default).
- If EA1 fails → keep CRISP-v1; publish (if at all) only as a limited fixed-budget synthetic prototype, or stop.
