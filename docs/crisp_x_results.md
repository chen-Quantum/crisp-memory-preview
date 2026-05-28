# CRISP-X (PM-CRISP) results — an honest negative experiment

*Pre-registered hypothesis (H-PMX): PM anisotropic-diffusion key canonicalization improves
noisy/paraphrased-key recall **and** lowers false-positive collisions vs CRISP-EA, without
hurting clean recall/updates. **Outcome: NOT supported.** PM-CRISP is reported as a negative
experiment; CRISP-EA remains the main method (per the decision rule).*

## Setup
- **PM-CRISP** (`addressing="pm"`): query keys are diffused over a k-NN graph of stored keys
  (PM conductance $w_{ij}=e^{-(d_{ij}/K)^2}$, `pm_iters` anisotropic steps) before top-κ anchor
  addressing; writes use the raw key (same as EA). New `confusable_entities` task (close-but-
  distinct names, swept `gap`). **330 configs × 3 seeds, 0 failures, ~30 s.** v1 & EA intact
  (selftest 4/4; EA/v1 numbers reproduced).

## Results (the six questions)
1. **Improve over EA on the target weakness? NO (both worse).** Noisy-key recall@1:
   | noise | v1 | EA | **PM** | dense VSA |
   |---|---|---|---|---|
   | 0.10 | 0.29 | **0.55** | 0.21 | 0.94 |
   | 0.25 | 0.17 | **0.50** | 0.29 | 0.84 |
   | 0.50 | 0.21 | **0.27** | 0.10 | 0.56 |
   PM is **below EA at every level** (and below v1 at 0.10). False-positive collision
   (confusable_entities, noise 0.25): PM **0.80** > v1 0.76 > EA **0.49** > dense **0.13** —
   PM is the **worst** CRISP variant on collisions.
2. **Preserve EA strengths? Yes (no regression on non-noise tasks).** Clean assoc_recall 1.000
   (=EA); update_accuracy 0.972 (=EA, same cells + destructive update); paraphrase 0.979 (=EA).
3. **Cost?** Query time **~4×** EA (0.63 ms vs 0.15 ms at N=32) from the per-query k-NN graph
   build + diffusion (O(N²) graph → grows quadratically). Write time ≈ EA.
4. **New failure mode? Yes.** PM *misdirects* noisy queries: diffusion pulls a noisy query toward
   whatever stored keys are nearby (often the wrong entity), so collisions rise at **all** gap
   levels, not just small gaps.
5. **Mathematically interesting for the paper?** As a **clean, explained negative**, yes — see analysis.
6. **Decision-rule branch:** **FAILURE → keep CRISP-EA as main; PM-CRISP is a documented negative
   experiment** (not a tradeoff variant). v1 and EA are untouched.

## Why it failed (honest mechanistic analysis)
- **The premise is unmet by the data.** PM edge-preserving diffusion needs **density-gap cluster
  structure** in the key manifold (regions to smooth within, boundaries to preserve). With
  char-n-gram embeddings of ~random entity names in $\mathbb R^{256}$, keys are roughly
  uniformly spaced singletons — there are no clusters/gaps for PM to exploit, so diffusion just
  drifts a noisy query toward arbitrary neighbors.
- **Fair-test caveats (stated, not excuses):** the implementation diffused the **query only**
  (writes used the raw key); the per-iter ablation was **noisy/non-monotonic** at this small
  scale (iters 0→0.50, 2→0.18, 4→0.61, 8→0.23) — i.e. high variance, *not* a clean monotone
  "diffusion always hurts." A fairer test (symmetric write+query canonicalization; multiple
  *aliases per entity* to create genuine clusters/gaps; larger $N$) is **untested**. We therefore
  conclude PM did not help **in this controlled setting**, not that PM addressing is
  fundamentally useless.

## Takeaway
CRISP-EA remains the main method. The noise/collision gap to dense VSA is still **open** — the
clean lesson is that dense-vector (full-overlap) addressing is hard to beat with a discretized
top-κ scheme plus diffusion when the key manifold has no cluster structure. Figures:
`public_release/figures/{ea_vs_pmx_noisy.png, collision_tradeoff.png, pm_mechanism_diagram.png, pm_failure_mode.png}`.
