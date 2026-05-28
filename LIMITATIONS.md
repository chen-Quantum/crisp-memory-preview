# Limitations

Written honestly. CRISP is a **prototype with controlled evidence**, not a finished LLM
component. The following are real and should temper any reading of the results.

## What is not proven
- **No real LLM integration.** All experiments are synthetic vectors or a lightweight local
  text-embedding fallback (char-n-gram hashing + random projection). CRISP has **not** been
  plugged into a transformer KV cache or an LLM fact store, and **not** tested on a real
  long-context / QA benchmark (e.g., LongBench, RULER, needle-in-haystack on a real model).
- **`recall@1` is identification, not reconstruction.** It scores whether the recovered vector
  is nearest to the correct value *within the stored vocabulary*. In high dimension random
  vectors are near-orthogonal, so identification is easy even at modest fidelity. The honest
  fidelity is **cosine ≈ 0.38** at the headline operating point — adequate to pick the right
  value from a set, **not** to regenerate exact content. For exact-text recall a value codebook
  / decoder head would be required and is untested at scale.
- **No crossover measured.** We never gave a baseline more budget than there are facts, so we
  cannot claim CRISP dominates the store-everything regime — only the sub-linear-budget regime.

## Where it fails
- **The iterative cancellation decoder is marginal.** On clean recall it gives ~0 gain over
  1-shot (and slightly lowers fidelity at ρ≈15). It helps **only under key-noise**, and it
  **hurts** when distractor mass dominates (AMP amplifies distractor interference). The novel
  decoder is therefore *not* the source of CRISP's value.
- **High-entropy, incompressible values + uniform queries** are capped by information theory at
  ≈ budget/H(value); no encoding trick beats that, and CRISP will not exceed subset memory there.
- **The strong decoder needs a key directory.** Without stored keys (addresses), only the
  degraded 1-shot mode is available.
- **Decoder stability.** AMP needed Onsager + damping + a reduced T to avoid divergence at ρ>1;
  beyond ρ≈15–30 the interference floor is too high to recover.

## Phase-2 stress-test findings (added)
- **Key-string addressing is brittle (mitigated in Phase 3, not cured).** CRISP-v1 hashes the
  key *string*, so a typo'd query key hits the wrong cells and recall collapses (1.00 → 0.27 at
  10% noise). **CRISP-EA** (embedding addressing, Phase 3) roughly **doubles** noisy-key recall
  (→ 0.53 at 10%, 0.43 at 25%) but still **does not match dense VSA** (0.87 / 0.79) — a *partial*
  fix, shown at small scale, at ~+50% write cost. Distinct entities with *similar real names*
  could collide under embedding addressing (the feared false-positive cost did not appear on
  synthetic random names; untested at scale). Real text would benefit from larger banks and
  a learned/stronger embedder. A further attempt to close the gap — **PM-CRISP** (Perona–Malik
  diffusion addressing) — **failed** (worse than EA on both noise and collision; an honest
  negative experiment, `crisp_x_results.md`). **The noise/collision gap to dense VSA remains open.**
- **Real-text validation reframed the addressing story (honest).** On a realistic text-fact
  benchmark with a **resolved-key pipeline** (alias→canonical resolution before addressing),
  **CRISP-v1 (hash) ≥ CRISP-EA (embedding) on every query type** — embedding addressing only
  helps for *raw, unresolved* noisy keys. So the earlier "CRISP-EA is THE main method" claim is
  **demoted**: CRISP is a *family* (v1 default for normalized keys, EA for raw noisy keys); the
  robust shared win is **fixed-budget coverage + destructive updates**, which beats vector
  retrieval at low budget and on updates/stale. The **value decoder works** (exact-answer
  accuracy ≈ recall@1) but absolute accuracy is **capped by the weak local char-n-gram embedder**
  (oracle ceiling ≈ 0.82); a semantic embedder + larger scale + a real long-context benchmark
  remain needed. CRISP **complements retrieval; it is not a solved LLM-memory system.**
- **Decoder, refined.** The AMP decode is marginal on clean recall but **load-bearing under
  query paraphrase** (0.495 vs 0.000 for 1-shot) — though that gain comes from decoding via the
  canonical key *directory*, not purely from interference cancellation.
- **Multi-hop compounding is real** for methods whose hop-1 is imperfect; CRISP avoids it only
  because its hop-1 is near-perfect on these synthetic vectors.

## What remains toy
- Scale is small: $d=256$, $N\le 2048$, CPU only. No paraphrase set richer than templated
  rephrasings; no multi-hop task was run (left as future work).
- The text layer is a hashing embedder, not a learned LM embedding; paraphrase robustness is
  therefore lexical, not semantic.
- Baselines are fair but simple (no in-situ H2O/SnapKV on a real model; no Titans/RMT trained baseline).

## What real LLM integration would need
1. A real embedder (or the model's own key/value activations) and an exact-value path
   (codebook or learned decoder) for content regeneration.
2. Integration as either (a) a compressed external fact memory queried by the model, or
   (b) a KV-cache re-encoding layer; measured on real long-context/QA benchmarks against
   strong in-situ baselines (SnapKV, H2O, RMT, Titans).
3. Scaling studies ($d$, $N$, κ, M) with the load threshold ρ characterized on real data.
4. Learned hashing / write-weights (surprise gating) as principled extensions, each ablated.

## Threats to validity
- The headline win is partly **metric-driven** (identification in high-$d$). We mitigate by also
  reporting fidelity (cosine) and by being explicit about what `recall@1` measures.
- Results are on controlled distributions; real text fact streams have correlations and query
  skews not fully captured here.
- One revision was applied (per the pre-registered rule); we report before/after and did not
  tune further, but any single revision risks mild overfitting to the diagnostic.
