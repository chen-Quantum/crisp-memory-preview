# Novelty pressure test

*Four shortlisted mechanisms, each scored on: (a) algorithmic? (b) new or rebranding?
(c) simple to implement locally? (d) can it beat a strong (non-strawman) baseline on a
controlled task? (e) what would kill it? (f) smallest convincing experiment? (g)
mathematical core. Then one is selected. Honesty over hype.*

---

## Idea 1 — CRISP: Cancellation-based Recall In Sparse suPerposition
A fixed-budget key→value memory that **spreads each bound (key⊗value) pair across k of M
cells** (IBLT-style sparse layout, continuous embeddings), retrieves by **unbinding +
iterative interference cancellation** (peeling: decode confident facts, subtract their
contribution, repeat), and handles **updates/contradictions** by a temporal/destructive
write so the latest value dominates and stale values fade.

- **(a) Algorithmic?** Yes — explicit write rule, decode rule, update rule, complexity.
- **(b) New or rebranding?** *Underexplored combination.* Components exist (VSA binding;
  IBLT sparse layout + peeling; resonator-style iterative cleanup; AMP cancellation). The
  combination — **continuous, approximate, embedding-keyed, sparse superposition with a
  peeling/cancellation decoder and a destructive-update algebra, characterized by
  rate–distortion + a load→recall phase transition, in the LLM-KV-memory context** — does
  not match any single line of prior work (see gaps G3–G6). Honest risk: closeness to
  resonator networks (factorization) and IBLT (exact keys) — must differentiate explicitly.
- **(c) Simple to implement?** Yes — pure NumPy/PyTorch; no training required for the core
  (binding via circular convolution/Hadamard; decode is linear algebra + iterations).
- **(d) Beat a strong baseline?** Plausibly, in a specific regime: at **high load + fixed
  bit budget**, average approximate recall over *all* facts should exceed (i) dense VSA
  superposition (clear — peeling removes crosstalk), and (ii) subset/eviction memory that
  stores only B exact pairs (when partial recall of many beats exact recall of few, esp.
  with redundant/structured values or skewed queries). It should **lose** at low load
  (store-everything wins) and to a full Hopfield/associative memory when budget ≥ #facts —
  this honest boundary is part of the result.
- **(e) What kills it?** If values are high-entropy and incompressible and queries uniform,
  information theory caps recall at budget/H(value) regardless of cleverness → no win over
  subset memory. If peeling rarely finds a "clean enough" cell (continuous keys too
  collided), the decoder stalls. Mitigations: target the redundant/structured/skewed
  regime; tune sparsity k and bank size M to the decodable side of the threshold.
- **(f) Smallest convincing experiment:** synthetic associative recall. N (key,value)
  pairs (random unit vectors), fixed float budget F. Sweep load N, sparsity k, budget F.
  Metric: mean top-1 value recall (and cosine) over all keys. Show CRISP's recall–vs–load
  curve has a higher "knee" than dense superposition and crosses subset memory at high
  load. One plot decides it.
- **(g) Mathematical core:** binding algebra (VSA) + sparse bipartite layout (IBLT) +
  iterative interference cancellation (AMP/peeling) + a **decoding threshold / density
  evolution** giving a graceful-degradation phase transition; destructive updates as
  vector subtraction.

## Idea 2 — Rate–distortion eviction (submodular facility location)
Keep the subset of facts minimizing expected retrieval distortion under an *online estimate
of the query distribution*; evict the item with least marginal coverage.
- (a) Yes. (b) **Weak novelty** — overlaps submodular summarization (Lin & Bilmes), DPP,
  facility-location exemplar selection, and the entire KV-eviction line (H2O/SnapKV). (c)
  Easy. (d) Beats recency/random when queries are skewed, but H2O-style heavy-hitter
  selection is a strong, very similar incumbent. (e) Killed by "it's just LFU-with-coverage";
  reviewers see DPP/MMR. (f) skewed-query recall vs H2O. (g) submodularity / (1−1/e).
- **Verdict:** real but crowded and incremental. Reject as the headline.

## Idea 3 — Leverage-score / coreset memory
Keep high statistical-leverage facts that span the "knowledge subspace" (CUR/CSSP).
- (a) Yes. (b) **Weak-medium** — leverage scores / coresets are classic; "keep what spans
  the space" ≈ DPP diversity again. (c) Medium (online leverage estimation). (d) Wins when
  facts are correlated/redundant. (e) Killed by overlap with DPP/coreset selection and by
  the fact that "span" ≠ "answerable query". (f) recall on correlated-fact streams vs DPP.
  (g) leverage scores, column-subset selection, spectral preservation.
- **Verdict:** elegant but selection-flavored and adjacent to known methods. Reject as headline.

## Idea 4 — MDL / predictive-residual memory
Spend budget only on facts not predictable from the rest (surprise/MDL).
- (a) Yes. (b) **Medium** — surprise-gated memory overlaps Titans (test-time surprise) and
  complementary-learning-systems ideas. (c) Medium (needs a predictor). (d) Wins on
  redundant streams. (e) Killed by overlap with Titans and by predictor quality being the
  real variable. (f) redundant-stream recall vs Titans-style surprise. (g) MDL / predictive coding.
- **Verdict:** good but the closest strong incumbent (Titans) is recent and prominent. Reject as headline; keep "surprise" only as a possible write-gate ablation.

---

## Decision
**Selected: Idea 1 — CRISP.** Reasons:
1. **Most distinctive mathematically** (coding-theory peeling + AMP cancellation + VSA
   algebra + a phase-transition characterization) rather than another selection heuristic.
2. **Lowest overlap with the crowded incumbents** (KV-eviction, Titans, DPP/submodular).
   Its nearest cousins (resonator networks, IBLT) solve *different* problems (factorization;
   exact-key recovery), which we will state explicitly and use as baselines/related work.
3. **Covers most requested axes with one coherent object:** compression (sparse
   superposition), updates/contradictions (destructive write), forgetting (decay),
   retrieval under distractors (cancellation), and a clean compression-vs-performance curve.
4. **Locally testable with a single decisive plot** and strong, non-strawman baselines
   (dense VSA, modern-Hopfield/stored-pair memory, subset/H2O-style eviction, random
   projection sketch, oracle).
5. **Honest about its boundary:** it is *not* a universal win; it wins in the high-load,
   fixed-budget, redundant/structured/skewed regime and degrades gracefully — a result we
   can show truthfully, including where it loses.

**Explicit non-claims:** not "state of the art," not "first ever," not a replacement for
attention or KV caches. It is a *prototype* of an underexplored memory encoding with
*controlled evidence* for specific hypotheses.

Proceeding to `method_blueprint.md`. No code until the blueprint defines the objects,
rules, complexity, and falsifiable hypotheses.
