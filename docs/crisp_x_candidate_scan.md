# CRISP-X — candidate physics/math extension scan

## Phase 1 — audit of CRISP-EA (current main method)

**What CRISP-EA already solves (controlled evidence):**
- Sub-linear **coverage at load** (identifies ~all facts at a fraction of store-everything budget; dense VSA collapses at load, subset methods capped at budget fraction).
- **Updates/contradictions** via destructive writes (update-acc 0.49–0.66; append-only collapses to 0.15).
- **Clean exact recall** (1.000) and **delayed recall** (recency-immune).
- **Partial** noise/paraphrase robustness from embedding addressing (≈2× over v1).

**What it does NOT solve:**
- **Noise robustness gap:** EA noisy-key recall 0.53/0.43/0.25 (noise 0.1/0.25/0.5) still trails **dense VSA 0.87/0.79/0.47**. EA's top-κ *discretization* of the key vector loses overlap structure that dense VSA keeps.
- **False-positive collisions:** EA 0.225 mean collision vs **dense VSA 0.109** (EA already beats v1's 0.294, but distinct-yet-similar keys still collide because embedding addressing clusters them).
- **Value decoding:** fidelity ≈ 0.38 (identification, not reconstruction).
- Untested at real scale / real entities; multi-hop only survives because hop-1 is near-perfect on synthetic vectors.

**The 1–2 most important weaknesses to attack now:**
1. **The noise/collision gap to dense VSA** — close it *while keeping coverage + updates*. This is the central tension: typos of an entity should map to the **same** cells (robustness) while distinct-but-similar entities should map to **different** cells (no collision). EA cannot separate these (it only sees the raw embedding).
2. (secondary) value decoding — but identification is acceptable for a fact-store, so lower priority.

**Not worth attacking right now:** multi-hop (not a measured weakness here), value→text decoding (needs a real LM; out of local scope), and "what to forget" beyond the existing decay (the budget/forget question is real but the coverage result already shows graceful degradation).

---

## Phase 2 — five candidate extensions

### A. PM-CRISP — Perona–Malik anisotropic-diffusion key canonicalization
- **Mechanism:** maintain a k-NN graph over stored key embeddings with **PM conductance** $w_{ij}=\exp(-(\lVert k_i-k_j\rVert/K)^2)$ (high within a cluster, ≈0 across an inter-entity gap). Run a few **anisotropic diffusion** steps $k_i \leftarrow k_i+\lambda\sum_j w_{ij}(k_j-k_i)$ to produce a **denoised/canonical** key per cluster; address cells by the *diffused* key (then existing top-κ anchors). Query keys are diffused against the graph before addressing.
- **Weakness attacked:** the noise/collision gap (#1) — *both* at once.
- **Why it might help:** edge-preserving diffusion is exactly "smooth within an entity (typos→canonical→same cells), preserve boundaries between entities (no merge→no collision)". Should push EA toward dense-VSA robustness on both axes.
- **Why it might fail:** if confusable entities have *no* density gap (embeddings too close), PM cannot separate them — and could even *merge* them (a new failure mode); cost of graph + diffusion at query.
- **Difficulty:** moderate (k-NN graph + iterative diffusion + a stopping rule). **Novelty risk:** low–moderate (graph diffusion is known; PM-for-memory-addressing is underexplored). **Smallest experiment:** a *confusable-entities* task (close-but-distinct names) + typo'd queries → measure noisy-key recall AND false-positive collision vs EA/dense.

### B. SG-CRISP — spin-glass / statistical-physics load controller
- **Mechanism:** define an **interference energy** of the bank, a **load temperature** $\rho=N\kappa/M$, detect proximity to the decoding phase transition, and trigger energy-based **forgetting**/anchor allocation (decay low-utility/high-crosstalk memories).
- **Weakness attacked:** load/interference at high compression (#5), what-to-forget (#8).
- **Why it might help:** a principled forget/allocate policy could extend the graceful-degradation regime.
- **Why it might fail:** risks reducing to "decay the least-useful" (LFU+decay) dressed in physics language — **decoration risk** unless the energy genuinely beats simple heuristics.
- **Difficulty:** moderate. **Novelty risk:** moderate–high (overlap with utility-based eviction). **Smallest experiment:** high-load recall vs simple decay/LFU forgetting.

### C. W-CRISP — wavelet/scattering multiscale memory
- **Mechanism:** coarse bank (stable facts) + fine bank (recent/exceptions); write by scale, read coarse→fine; budget split between scales.
- **Weakness attacked:** long timelines, stale updates (#4).
- **Why it might help:** separates slow/fast memory (complementary-learning-systems flavor).
- **Why it might fail:** destructive updates already handle staleness; marginal gain; "wavelet/scattering" risks being decoration over a two-tier cache.
- **Difficulty:** moderate. **Novelty risk:** moderate. **Smallest experiment:** long conversation timeline with stable + frequently-updated facts.

### D. G-CRISP — group-word / Cayley-graph compositional keys
- **Mechanism:** represent keys as **words over generators** (entity·relation·time), canonical/normal form, address by Cayley-graph neighborhoods; updates act as group operations.
- **Weakness attacked:** multi-hop / relation composition / aliases (#7).
- **Why it might help:** principled compositional + multi-hop addressing.
- **Why it might fail:** multi-hop wasn't a measured weakness here; value is mainly for relational data our tasks don't emphasize; highest complexity.
- **Difficulty:** high. **Novelty risk:** high (interesting but may not measurably help our weaknesses). **Smallest experiment:** relation-composition / 2–3-hop task with aliases.

### E. QS-CRISP — quantum-inspired sketching / measurement design
- **Mechanism:** random measurement bases / classical-shadow-style sketches / complex binding to improve compressed **value recovery** and add **uncertainty** estimates (runs classically).
- **Weakness attacked:** value decoding (#3), recovery quality, uncertainty.
- **Why it might help:** richer sketches *might* improve fidelity beyond the ≈0.38 floor.
- **Why it might fail:** HRR already uses complex/FFT binding; "quantum" framing risks **metaphor**; user explicitly cautioned against it; speculative gain.
- **Difficulty:** moderate–high. **Novelty risk:** high (metaphor risk). **Smallest experiment:** value-fidelity / uncertainty-calibration vs CRISP-EA.

**Selection is made in `crisp_x_decision.md`.**
