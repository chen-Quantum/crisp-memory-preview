# CRISP-X — decision

## Chosen extension: **PM-CRISP** (Perona–Malik anisotropic-diffusion key canonicalization)

### Why this one
CRISP-EA's single most important open weakness is the **noise/collision gap to dense VSA**, and
its root cause is a precise tension: *typos/paraphrases of one entity should map to the same
cells (robustness), while distinct-but-similar entities should map to different cells (no
collision).* EA sees only the raw embedding and cannot separate these.

**Perona–Malik anisotropic diffusion is the mechanism built for exactly this tension.** Edge-
preserving diffusion smooths *within* a region while *preserving boundaries*: applied to a graph
of stored key embeddings, it pulls noisy variants of one entity toward a shared canonical point
(→ identical cells → robustness) while a low-conductance gap between distinct entities stops them
from merging (→ preserved cells → no collision). This is a **real operational mechanism**, not
decoration: it changes the addressing input from the raw key to a graph-denoised key.

It also scores best on the selection criteria: real algorithmic mechanism (graph PDE + conductance
+ stopping rule), genuine mathematical interest, a **likely measurable** gain on the headline
weakness, **low implementation risk** (k-NN graph + a few diffusion iterations; reuses EA's
top-κ anchor addressing), clear public-research value, and honest novelty (PM-for-memory-
addressing is underexplored, with no overclaim).

### Why the others were rejected
- **B (spin-glass load controller):** attacks a secondary weakness (load/forget) and risks being
  "decay the least-useful" dressed in physics language — decoration risk, the user's red line.
- **C (wavelet/multiscale):** staleness is already handled by destructive updates; marginal gain;
  multiscale framing risks decorating a two-tier cache.
- **D (group-word/Cayley):** mathematically attractive but targets multi-hop, which is **not** a
  measured weakness here; highest complexity; unlikely measurable gain on our tasks.
- **E (quantum-inspired sketching):** explicit metaphor risk; HRR already uses complex/FFT binding;
  the user cautioned against quantum framing; speculative gain on value fidelity.

### Exact hypothesis (pre-registered)
> **H-PMX:** Replacing CRISP-EA's raw-embedding addressing with PM-diffused (anisotropic, edge-
> preserving) key canonicalization will **improve noisy/paraphrased-key recall and reduce the
> false-positive collision rate** on a *confusable-entities* task — moving toward dense-VSA-level
> robustness — **without** degrading clean exact recall, update accuracy, or sub-linear coverage,
> at acceptable extra cost.

### What counts as SUCCESS
- Noisy-key recall: PM-CRISP **> CRISP-EA** by a clear margin (e.g., closes ≥⅓ of the EA→dense gap),
  AND false-positive collision rate **< CRISP-EA**, on the confusable-entities task.
- Clean exact recall ≥ EA − 0.02; update accuracy ≥ EA − 0.02; coverage at load ≈ EA.
- Cost overhead bounded (graph+diffusion adds modest write/query time; no budget increase — the
  graph/conductance are derived from stored keys, not extra stored bank).

### What counts as FAILURE
- No noisy-key improvement over EA, **or** collision rate not reduced (PM didn't separate confusables),
  **or** it **merges** distinct entities (collision *worse* / exact recall drops) — a real failure mode.
- Or the gains require so much tuning / cost that they are not worth it.
**Decision rule:** success → PM-CRISP becomes the main method; mixed → present as a tradeoff;
failure → keep CRISP-EA as main, report PM-CRISP honestly as a negative experiment. Do not hide failures.
