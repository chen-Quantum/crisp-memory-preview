# CRISP: Cancellation-based Recall In Sparse suPerposition
### a fixed-budget, update-aware key–value fact memory that complements retrieval, with situational hash/embedding addressing

*May 2026*

## Abstract

We study how to store many key–value facts in a memory whose size is fixed and much
smaller than the number of facts, while still recovering most facts approximately and
supporting overwrites. CRISP binds each key to its value by circular convolution,
scatters every binding across κ of M memory cells chosen by fixed hashes, and reads
back either by a one-shot query-driven unbinding or by an iterative
interference-cancellation decoder borrowed from approximate message passing and
invertible-Bloom peeling. The per-cell crosstalk mixes a *load* ρ = Nκ/M of facts
rather than all N, which is what makes sub-linear coverage possible. On a controlled
1776-row synthetic sweep against ten baselines, the sparse-coverage encoding identifies
99.7% of facts at a 10% memory budget where a single dense superposition reaches 5.9%
and subset/eviction reaches ≈10%; destructive updates recover the latest value at 0.658
accuracy versus 0.152 for an append-only variant. Addressing is *situational*: a fact's
cells can be chosen by hashing the key string (**CRISP-v1**) or by the key *embedding* —
the top-κ nearest seeded anchors (**CRISP-EA**) — at the same budget. Embedding
addressing *partially fixes* the key-string-noise collapse on *raw, unresolved* noisy
keys, roughly *doubling* noisy-key recall (e.g. 0.27 → 0.53 at 10% noise); but on a
realistic *resolved-key* pipeline, where an alias/normalization layer maps queries to a
canonical key first, plain hash addressing is the better default — CRISP-v1 ≥ CRISP-EA on
every query type — because resolved keys make hashing exact while embedding adds collision
noise. We therefore do *not* claim CRISP-EA is a strict upgrade: it is the variant for raw
noisy keys, v1 for normalized keys. On a real-text validation of 142 facts and 254 queries
with a value-codebook decoder that returns *exact text answers*, CRISP attains overall
exact-answer accuracy 0.79 (v1) and 0.64 (EA) against 0.24 for vector retrieval and an
oracle ceiling of 0.82, with its largest margin at low budget (0.75 vs. 0.05 at a 10%
budget) and on updates (0.98 vs. 0.35, stale rate 0.00 vs. 0.01); the decoder gives
exact-answer accuracy ≈ identification recall. We are candid that the iterative decoder is
the weaker part of the story: it is marginal on clean recall, helps materially only under
key noise, and can hurt under heavy distractors. The *strongest* evidence is the
sparse-coverage encoding together with the destructive-update algebra and exact-answer
decoding; the *weakest* is the iterative-cancellation decoder. CRISP is therefore a
*fixed-budget, update-aware external fact memory that complements retrieval, not a solution
to all LLM memory*, and the clear next step is a semantic embedder, larger scale, and a
real-text benchmark on a live model (Section 6).

> **CRISP is a prototype with controlled evidence, not a finished system; it makes no
> state-of-the-art claim and is not a new physical or learning law.**

## 1. Introduction

Memory for LLM-like systems sits between two extremes. *Store-everything* schemes — a
transformer KV cache, a kNN datastore, or a modern Hopfield network — give exact recall
but use memory that grows linearly with the number of stored facts N. *Dense
superposition* — vector-symbolic / hyperdimensional representations (VSA/HDC) — packs
every key–value pair into one fixed vector, but crosstalk grows with N and recall
collapses at high load; at high load a stored associative memory is known to beat a
single dense superposition at equal reliability (Clarkson et al., 2023, arXiv:2301.10352).

This paper asks a narrow question. With a *fixed* budget of M vectors, M ≪ N, can a
*sparse, decodable* superposition recover *many* facts approximately, degrade gracefully
rather than failing all at once, and treat *updates and contradictions* as a first-class
operation? CRISP combines three ingredients toward that question: a sparse κ-of-M layout
in the spirit of invertible Bloom lookup tables (Goodrich & Mitzenmacher, 2011),
holographic binding to attach a value to a key (Plate, 1995), and an
interference-cancellation read in the spirit of approximate message passing and
sparse-superposition codes (Donoho et al., 2009; Rush et al., 2017).

**What we claim, and what we do not.** CRISP is a prototype with controlled evidence,
not a finished system; it makes no state-of-the-art claim and is not a new physical or
learning law. It has not been integrated into a real model. Our strong, reproducible
results are a coverage result (many facts at a sub-linear budget) and an update result
(latest-write-wins forgetting). Our headline recall metric measures *identification* of
the right value within the stored vocabulary, which is easy in high dimension because
random vectors are nearly orthogonal; raw reconstruction *fidelity* is modest (cosine ≈
0.38). And the component that sounds most novel — the iterative decoder — turns out to
be the least convincing: it is largely marginal on clean recall. We report all of this
plainly in Sections 5 and 6.

## 2. Related work

**Long-context, recurrent, and compressive transformers.** Transformer-XL (Dai et al.,
2019) carries a FIFO cache of past hidden states; the Compressive Transformer (Rae et
al., 2020) adds a second pooled FIFO behind it. Recurrent Memory Transformer (Bulatov et
al., 2022, arXiv:2207.06881) passes a small set of learned memory tokens between
segments. Memorizing Transformers (Wu et al., 2022) do kNN lookup into a
non-differentiable store of past activations. State-space models — HiPPO, S4, and Mamba
(Gu & Dao, 2023, arXiv:2312.00752) — compress history into a fixed continuous state
optimized for signal reconstruction. These compress by pooling, recurrence, or
function-approximation; none is an addressable key→value store with explicit control of
interference, and recall of specific facts under contradiction is not the target (survey:
arXiv:2311.12351).

**KV-cache eviction and quantization.** A large and crowded line of work decides *which*
tokens or heads to keep: H2O keeps recent and high cumulative-attention tokens (Zhang et
al., 2023, arXiv:2306.14048), SnapKV keeps tokens an observation window attends to (Li et
al., 2024, arXiv:2404.14469), Ada-KV and CompressKV adapt per-head budgets
(arXiv:2407.11550; arXiv:2508.02401), and StreamingLLM keeps attention sinks plus a
window (Xiao et al., 2023, arXiv:2309.17453); KIVI instead lowers bits per entry
(arXiv:2501.19392). This space is about selection or quantization, not about re-encoding
many facts into a shared, decodable sub-linear structure — which is the gap we target.

**Associative / Hopfield memory.** Hopfield networks and Dense Associative Memory
(Hopfield, 1982; Krotov & Hopfield, 2016), and the modern Hopfield view in which softmax
attention is one-step retrieval with exponential capacity (Ramsauer et al., 2020,
arXiv:2008.02217), store every pattern explicitly and so use memory linear in N; capacity
theory via spherical codes (arXiv:2410.23126) stays in that store-every-pattern regime.
CRISP trades exactness for sub-linear size and graceful degradation.

**VSA / HDC and resonator networks.** Holographic Reduced Representations (Plate, 1995),
MAP, and hyperdimensional computing (Kanerva, 2009) bind a key to a value and bundle
pairs into one vector; capacity analyses quantify how many pairs survive before recall
fails (Kleyko et al., 2021, arXiv:2106.05268; Clarkson et al., 2023, arXiv:2301.10352).
Resonator networks (Frady et al., 2020, arXiv:1906.11684; Kent et al., 2020,
arXiv:2007.03748) iterate "search in superposition" to *factor* one composite
hypervector into known codebook factors. This is the closest cousin to our decoder, and
the main thing to differentiate against: resonators factor a single product against fixed
codebooks, whereas CRISP peels *many* sparsely scattered pairs out of a shared bank.

**Sketching and coding-theory primitives.** Bloom and Count–Min sketches (Bloom, 1970;
Cormode & Muthukrishnan, 2005) give sub-linear set/frequency summaries for exact keys;
invertible Bloom lookup tables (Goodrich & Mitzenmacher, 2011) add a peeling decoder that
recovers all pairs while the load is below threshold. Frequent Directions (Liberty, 2013)
gives a low-rank matrix sketch. Approximate message passing (Donoho et al., 2009) and
sparse-superposition codes (Rush et al., 2017) decode by iterative interference
subtraction with a density-evolution threshold. CRISP borrows the sparse layout from IBLT
and the cancellation idea from AMP, but operates on *continuous, approximate* embedding
keys rather than exact discrete keys with checksums.

## 3. Method

**Objects.** Keys k_i ∈ ℝ^d and values v_i ∈ ℝ^d are unit vectors, i = 1,…,N; the stream
may overwrite a key. The memory *bank* is C = (c_1,…,c_M) with c_m ∈ ℝ^d; the budget is
Md floats with M ≪ N. Binding ⊛ is circular convolution (a holographic reduced
representation),

    k ⊛ v = F⁻¹( F(k) ⊙ F(v) ),

with an approximate inverse (involution) k† such that k† ⊛ (k ⊛ v) ≈ v for random unit k.
A fixed family of κ hashes assigns fact i to a cell set

    S_i = { h_1(k_i), …, h_κ(k_i) } ⊂ {1,…,M},   |S_i| = κ ≪ M.

Each fact may carry a write weight w_i > 0 (recency or confidence), and the bank may
undergo a global decay λ ∈ [0,1). An optional key directory K = {k_i} keeps cheap
addresses exactly while compressing the expensive values, and enables the strongest
decoder.

**Write, update, decay.** A write adds the binding to the fact's κ cells. An update first
estimates the current value and then writes a *destructive* correction so that the stale
binding cancels and the new one dominates:

    write:   c_m += w_i (k_i ⊛ v_i),                                  m ∈ S_i
    update:  c_m += k_i ⊛ ( w_i^new · v_i^new − w_i^old · v̂_i^old ),  m ∈ S_i
    decay:   c_m *= (1 − λ),                                          ∀ m

This makes overwrites and contradictions an O(κ) vector operation: the latest write
dominates and stale content fades, by construction rather than as a bolt-on.

**Read.** The cheap read unbinds the query from its own cells and averages:

    RETRIEVE_1SHOT(q) = normalize( (1/κ) · Σ_{m ∈ S(q)} q† ⊛ c_m )

The stronger read estimates all values jointly and cancels their mutual interference.
With a key directory it iterates a reconstruct–residual–refine loop; the residual
R = C − Ĉ is the crosstalk not yet explained by current estimates.

### Algorithm: CRISP (DECODE_AMP)

```
Inputs: bank C, key directory K, rounds T.

v̂_i ← 0  for all i ∈ K
repeat T times:
    Ĉ_m ← Σ_{i: m ∈ S_i} w_i (k_i ⊛ v̂_i)          # reconstruct bank from estimates
    R   ← C − Ĉ                                    # residual crosstalk (Onsager-corrected)
    for i ∈ K (optionally confidence-ordered):
        v̂_i ← project( v̂_i + (1/κ) Σ_{m ∈ S_i} k_i† ⊛ R_m )  with EMA damping
return {v̂_i}
```

`project` = normalize, or snap to the nearest value-codebook atom (discrete peeling:
decode the most confident fact, subtract its exact contribution from C, repeat — the
continuous analogue of IBLT's count-1-cell peeling). For a single query q, run the loop
but read out only v̂_q; the other estimates serve to clean q's cells.

**Complexity and load.** A write, update, or one-shot read costs O(κ · d log d) (the
log d is the FFT). The bank is O(Md), fixed and sub-linear in N. The full decoder over
all facts for T rounds costs O(T · Nκ · d log d) time and O(Md + Nd) memory. Crucially,
each cell mixes about

    ρ = Nκ / M

facts — not all N. This *load* ρ is the single parameter governing a decoding threshold
in the density-evolution sense: below it the residual can be peeled away, above it the
interference floor is too high. Sparsity (κ ≪ M) is what keeps ρ, and hence crosstalk,
small enough for sub-linear coverage; the core is training-free, with only
{d, M, κ, T, λ, w} as hyperparameters.

## 4. Experiments

**Tasks.** (i) *Associative recall*: store N random unit key–value pairs at a fixed float
budget and query every key. (ii) *Text facts*: the same, with a lightweight char-n-gram
hashing embedder standing in for a learned encoder. (iii) *Updates*: a stream that
overwrites keys, scoring whether the *latest* value is returned and whether stale values
are suppressed.

**Baselines (ten, no strawmen).** Oracle store-all (unbounded memory, upper bound);
subset/eviction at the same budget via sliding window, reservoir sampling, and random
keeping; a frequency/heavy-hitter and a summary memory; vector retrieval at budget; a
single dense VSA superposition; and the two CRISP ablations, CRISP-1shot (no
cancellation) and CRISP-NoUpdate (append-only), which isolate the decoder and the
destructive update respectively.

**Protocol.** A deterministic, resumable sweep of 1776 rows with 0 failures: 10 methods ×
three tasks × budget ∈ {0.05, 0.1, 0.25, 0.5} (as a fraction of store-all) × N ∈ {256,
512, 1024, 2048} × 3 seeds, plus (κ, T) ablations and paraphrase/noise/distractor
diagnostics; d = 256, single CPU, ≈ 31 min wall-clock.

**Metrics.** `recall@1` is *identification*: is the recovered vector nearest to the
correct value within the stored vocabulary? In high dimension random vectors are
near-orthogonal, so this is easy even at modest fidelity. `mean_cosine` is raw
reconstruction *fidelity* — the honest quality of the recovered vector. We report both,
and we never let identification stand alone. The update task adds `update_accuracy`
(latest value returned) and `stale_suppression`.

## 5. Results

**Coverage: many facts at a sub-linear budget (strong, real).** Table 1 reports
associative recall at a 10% budget, N = 2048. CRISP identifies 99.7% of facts where dense
superposition reaches 5.9% (all N collide in one vector) and subset/eviction methods
reach ≈10% (they can keep only about budget·N pairs). This is the central thesis: at a
sub-linear budget, *approximate recall of many* beats *exact recall of few*. The honest
caveat sits in the second column: the recovered vector has cosine ≈ 0.38 to the truth —
good enough to pick the right value out of a vocabulary, not to reconstruct it exactly.

**Table 1.** Associative recall at a 10% budget, N = 2048. `recall@1` is identification;
`mean_cosine` is reconstruction fidelity.

| Method | recall@1 | mean_cosine |
|---|---|---|
| Oracle (store-all) | 1.000 | 1.000 |
| **CRISP** | **0.997** | 0.38 |
| Sliding window / reservoir / retrieval / summary / random | 0.100 | 0.10–0.27 |
| Dense VSA (single superposition) | 0.059 | 0.12 |

*(Figure: `recall@1` vs N at 10% budget — CRISP stays near 1.0 as load grows while dense
VSA falls to 0.059 and subset baselines sit near 0.10; the CRISP-1shot and CRISP-AMP
curves overlap, which is itself the honest-negative finding of H2.)*

**Budget sweep.** Sweeping the budget at N = 1024, CRISP stays near 1.0 across all tested
budgets; subset recall rises linearly but is capped at the budget ratio (here ≤ 0.5). We
did not give any baseline more budget than there are facts, so we make *no* claim about
the store-everything regime: a genuine crossover, where storing everything wins, lies
outside this sweep, and we say so rather than imply universal dominance (H3).

**Destructive updates handle contradictions (strong, real).** Table 2 shows the update
task averaged over N and budget. CRISP returns the latest value at 0.658 accuracy, ahead
of every baseline, while the append-only ablation collapses to 0.152 accuracy with 0.565
stale suppression. Destructive bank editing is therefore essential, and the
update/forgetting algebra (H4) is confirmed.

**Table 2.** Update task, mean over N and budget.

| Method | update_accuracy | stale_suppression |
|---|---|---|
| Oracle | 1.000 | 1.000 |
| **CRISP (destructive)** | **0.658** | 0.992 |
| CRISP-1shot | 0.595 | 0.991 |
| Subset baselines | 0.549 | ≈ 1.000 |
| **CRISP-NoUpdate (append)** | **0.152** | 0.565 |
| Dense VSA | 0.000 | 0.808 |

**The iterative decoder is a mixed result (honest negative for H2).** This is the part we
are most careful about. On clean recall, CRISP-AMP versus CRISP-1shot `recall@1` gaps are
tiny (+0.000 to +0.0016 at ρ ≈ 15), and AMP slightly *lowers* fidelity there (cosine
0.375 vs 0.392): one-shot is already near the ceiling in high dimension, so there is
little crosstalk left to cancel. Following a single pre-registered revision we reduced T
from 4 to 2 and added an Onsager term with EMA damping to stop divergence at ρ > 1; this
stabilized the decoder but did not make H2 strongly positive. The cancellation earns its
place only under key noise: at noise σ = 0.2, CRISP-AMP reaches 0.476 while CRISP-1shot
reaches 0.000 (H5). But under heavy distractors (×4) it *backfires* — CRISP-1shot 0.689
beats CRISP-AMP 0.567, because the iteration amplifies distractor mass. Paraphrased
queries degrade gracefully, with only a small (≈ +0.05) cancellation gain. We do not
headline the decoder.

### Phase 2: realism stress-tests

A second sweep (1020 rows, 0 failures, ≈ 1 min) replaces random vectors with five more
LLM-like tasks built on the char-n-gram embedder. The honest outcomes both strengthen and
bound the realistic case. *Delayed recall*: CRISP holds `recall@1` = 1.000 across delays
{0, 16, 64, 256} because hash addressing is recency-immune, while a sliding window
collapses to 0 once early facts are evicted. *Conversation timeline* (a stream with
mid-dialogue contradictions plus distractors): CRISP-AMP leads update-accuracy at 0.613,
ahead of CRISP-NoUpdate (0.527), a summary memory (0.571), and dense VSA (0.280) — so the
destructive-update algebra carries over to realistic text. *Paraphrase*: CRISP-AMP reaches
0.495 versus 0.000 for CRISP-1shot, but we are explicit that this gain comes from decoding
via the canonical key *directory* (a perturbed query vector never reaches the unbinding
step), not from interference cancellation per se. *Multi-hop*: CRISP is near-perfect at
hop 1, so 2-hop accuracy holds at ≈ 1.000; error compounding is real but visible only for
weaker methods whose hop 1 is already imperfect (summary 0.35 → 0.17, reservoir
0.19 → 0.06).

**Noisy entity names (the key limitation).** When the *query key string* is perturbed by
typos or case changes, CRISP collapses (1.000 → 0.276 → 0.156 at string-noise {0, 0.1,
0.5}) because it addresses cells by hashing the key *string*, so a perturbed key maps to
the wrong cells. Dense VSA stays comparatively robust (0.870 → 0.474) because it unbinds
with the key *vector*. The honest reading is architectural: CRISP needs embedding-based
addressing before it can handle real text, which is exactly the next subsection.

### CRISP-EA: embedding-based addressing

The Phase 2 limitation is purely a *cell-selection* problem: a perturbed key string
hashes to unrelated cells. **CRISP-EA** fixes only that rule and leaves binding, sparse
superposition, destructive updates, decay, and the AMP decoder untouched. Maintain a
fixed bank of M anchor vectors A ∈ ℝ^{M×d} drawn as *seeded* random unit vectors; like
the hash family, the anchors are a deterministic function of a seed (regenerable, *not*
counted in the budget), so the bank C is still the only stored state and the budget
comparison stays fair. For a key with unit embedding k, the cells are the top-κ
best-aligned anchors,

    S(k) = top-κ argmax_m ⟨ A_m, k ⟩.

Nearby embeddings — typos, paraphrases, and keys that share char-n-grams under the local
embedder — produce *overlapping* top-κ anchor sets, hence overlapping cells and graceful
recall, mirroring why dense VSA was robust in Phase 2. At query time the same rule
selects cells from the *query* key embedding. We compare three variants: `hash` (v1,
default, unchanged), `embedding` (CRISP-EA), and `hybrid` (⌈κ/2⌉ hash cells plus ⌊κ/2⌋
embedding cells). Cell selection costs O(Md) anchor cosines rather than O(κ) hashes, so
writes cost ≈ +50%; query time is unchanged because the AMP decode dominates. v1 is
preserved exactly as `addressing="hash"`.

**Results (a real but partial fix).** On a 774-row Phase 3 sweep (0 failures), CRISP-EA
roughly *doubles* noisy-entity-name `recall@1` over v1: from 0.27 → 0.53 at 10%
key-string noise, 0.26 → 0.43 at 25%, and 0.14 → 0.25 at 50%. Crucially, a dense VSA
superposition stays *more* robust (0.87 / 0.79 / 0.47): CRISP-EA narrows about half the
gap but does not close it, so the limitation is mitigated, not cured. The fix is not
bought at the expense of the other axes: conversation-timeline `update_accuracy` is EA
0.49 ≥ v1 0.41, and clean associative-recall exact recall is 1.000, equal to v1. The
feared false-positive collision cost did *not* appear at this synthetic scale — random
names are not similar enough to collide in κ = 3 cells, so the collision rate stays at
0.000 as in v1 — but we expect it to surface with truly similar *real* entity names
(untested). The `hybrid` variant underperformed `embedding` on both robustness and
updates, so CRISP-EA is the recommended default.

**Table 3.** CRISP-EA (embedding addressing) vs. v1 (hash) on `noisy_entity_names`
`recall@1`, by key-string noise. EA roughly doubles noisy-key recall but a dense VSA
baseline stays more robust — a partial fix, not a cure. Clean exact recall and update
accuracy are retained.

| Key-string noise | 10% | 25% | 50% |
|---|---|---|---|
| CRISP-v1 (hash) | 0.27 | 0.26 | 0.14 |
| **CRISP-EA (embedding)** | **0.53** | **0.43** | **0.25** |
| Dense VSA (single superposition) | 0.87 | 0.79 | 0.47 |

*(Figure `v1_vs_v2_noisy_keys.png`: `recall@1` versus key-string noise — CRISP-EA
(embedding addressing) is partially robust, roughly double v1, but a dense VSA
superposition is still more robust, so embedding addressing mitigates rather than cures
the key-noise collapse.)*

**Pre-registered hypotheses, summarized honestly.**

- **H1 (graceful degradation) — PASS.** CRISP ≫ dense VSA at load (0.997 vs 0.059 at N =
  2048, 10% budget; ≈ 17×).
- **H2 (peeling matters) — WEAK / honest-negative for clean recall.** AMP adds essentially
  nothing over one-shot on clean identification and slightly lowers fidelity; one revision
  stabilized but did not rescue it.
- **H3 (crossover) — none within range.** No baseline was given budget exceeding the fact
  count, so we make no store-everything claim.
- **H4 (updates) — PASS.** Destructive editing leads every baseline; append-only collapses.
- **H5 (robustness) — nuanced.** Cancellation is essential under key noise but hurts under
  heavy distractors.
- **EA1–EA3 (Phase 3) — PASS, partially.** CRISP-EA roughly doubles noisy-key recall
  (EA1, partial: dense VSA still ahead), retains update accuracy (EA2) and clean exact
  recall (EA3); write cost ≈ +50% (EA5). CRISP-EA becomes the recommended addressing.

### A negative experiment: PM-CRISP (Perona–Malik addressing)

**Motivation.** CRISP-EA narrows but does not close the noise/collision gap to dense VSA,
and that gap has a precise shape: typos of one entity should map to the *same* cells
(robustness), while distinct-but-similar entities should map to *different* cells (no
collision). Edge-preserving (Perona–Malik) anisotropic diffusion is the classical
mechanism built for exactly that tension, so we tested **PM-CRISP**, which diffuses a
query key over a k-NN graph of stored keys (conductance w_ij = exp(−(d_ij/K)²), a few
anisotropic steps) before the top-κ anchor addressing; writes still use the raw key.

**Result: it did not help.** On a 330-config × 3-seed sweep (0 failures), PM-CRISP
noisy-key `recall@1` is *below* CRISP-EA at every noise level (0.21 / 0.29 / 0.10 at noise
{0.10, 0.25, 0.50} vs. EA 0.55 / 0.50 / 0.27; dense VSA 0.94 / 0.84 / 0.56), and its
false-positive collision rate is the *worst* of the family (0.80 vs. EA 0.49, dense 0.13),
at ≈ 4× the query cost (0.63 ms vs. 0.15 ms at N = 32, from the per-query O(N²) graph build
plus diffusion). The non-noise axes are untouched: clean exact recall 1.000, update
accuracy 0.972, and paraphrase 0.979 all equal CRISP-EA.

**Cause.** PM edge-preserving diffusion needs density-gap cluster structure in the key
manifold — regions to smooth within, boundaries to preserve. With char-n-gram embeddings
of ≈random entity names in ℝ^256 the keys are roughly uniformly spaced singletons, with no
clusters or gaps to exploit, so diffusion simply drifts a noisy query toward arbitrary
neighbors and *misdirects* it — raising collisions rather than lowering them.

**Conclusion and fair-test caveats.** Within the CRISP family, embedding addressing (EA) remains the better of the two noisy-key variants tested here; PM-CRISP is
reported as an honest negative. We do not overstate it: the test diffused the *query* only
(writes used the raw key), the per-iteration ablation was noisy and non-monotonic at this
small scale, and a fairer setup — symmetric write-and-query canonicalization, multiple
aliases per entity to create genuine clusters/gaps, and larger N — is untested. We
therefore conclude PM did not help *in this controlled setting*, not that PM addressing is
fundamentally useless; the noise gap to dense VSA stays open.

*(Figure `collision_tradeoff.png`: honest negative — PM-CRISP is dominated by CRISP-EA on
the recall/collision tradeoff, with lower noisy-key recall and higher false-positive
collision rate, so CRISP-EA remains the recommended addressing.)*

### Real-text validation and a value decoder

A final pre-publication test moves from random vectors to realistic generated facts
(people, cities, organizations, projects, with aliases and updates): 142 facts (109
canonical plus 33 alias links) and 254 queries across eight types (exact, typo, alias,
paraphrase, update, stale, similar-entity, budget-pressure), a 20,574-row sweep with 0
failures. Two changes make the evaluation more credible.

**A value decoder returns exact text answers.** Rather than scoring identification alone,
a *value-codebook decoder* maps each recovered vector to the nearest value string and
hence to an *exact text answer*; we now report `exact_answer_accuracy`, not merely vector
identification. It works: the decoded exact-answer accuracy tracks identification recall
(CRISP-EA 0.635 exact-answer vs. 0.602 recall@1 — the codebook nearest-neighbor even
corrects some near-misses). The oracle ceiling here is 0.82, and we are explicit that this
ceiling is *capped by the weak local char-n-gram embedder*, not by the memory: a stronger
semantic encoder should raise everyone.

**CRISP ≫ vector retrieval at a fixed budget.** Overall exact-answer accuracy is CRISP-v1
0.79, CRISP-EA 0.64, dense VSA 0.60, vector retrieval 0.24, oracle 0.82. The gap widens as
the budget tightens: at a 10% budget, v1 0.75 / EA 0.65 / vector retrieval 0.05. CRISP
holds all facts sub-linearly and decodes any of them, whereas vector retrieval drops most
facts when the budget is small and only approaches CRISP at a high budget. On updates the
separation is decisive and method-independent: `update_accuracy` is 0.98 (v1 = EA) versus
0.35 for vector retrieval, with a stale-answer rate of 0.00 for CRISP versus 0.01. This is
the robust, shared contribution — fixed-budget coverage plus destructive-update/stale
suppression — that holds regardless of the addressing rule.

**Table 4.** Real-text validation (142 facts, 254 queries, value-codebook decoder for
exact text answers). CRISP beats vector retrieval at a fixed budget — most at low budget
and on updates — and on this *resolved-key* pipeline plain hash addressing (v1) edges out
embedding addressing (EA). The oracle ceiling is capped by a weak local char-n-gram
embedder.

| Method | Exact-answer acc. (overall) | at 10% budget | update_accuracy |
|---|---|---|---|
| Oracle | 0.82 | — | 1.000 |
| **CRISP-v1 (hash)** | **0.79** | **0.75** | **0.98** |
| CRISP-EA (embedding) | 0.64 | 0.65 | 0.98 |
| Dense VSA (single superposition) | 0.60 | — | — |
| Vector retrieval | 0.24 | 0.05 | 0.35 |

**An honest reframe of the addressing story.** The pipeline here is realistic in a way
that changes our earlier framing: a normalization/alias layer *resolves* typo and alias
queries to the canonical key before addressing. On this resolved-key pipeline, **CRISP-v1
(hash) ≥ CRISP-EA (embedding) on every query type**: typo 0.78 vs. 0.57, alias 0.76 vs.
0.64, exact 0.72 vs. 0.52 (and they tie on update and stale). Once a query is resolved to
a canonical key-id, hashing addresses it *exactly*, while embedding addressing only adds
collision noise. The implication is the opposite of a strict upgrade: *CRISP-EA's
embedding addressing helps only for raw, unresolved noisy keys — the earlier synthetic
regime; once a normalization/alias layer exists, plain CRISP-v1 is better.* CRISP is
therefore best read as a *family*: v1 (hash) is the default for normalized keys, EA
(embedding) is for raw noisy keys, and the robust shared contribution is fixed-budget
coverage with destructive updates. On similar-entity collisions, v1 is the best of the
practical methods (collision rate 0.20, below EA 0.37 and well below vector retrieval
0.76).

*(Figures `real_text_exact_accuracy.png`, `real_text_per_query_type.png`: exact-answer
accuracy overall and by query type — CRISP complements retrieval at a fixed budget with
its largest margin at low budget, and on the resolved-key pipeline CRISP-v1 ≥ CRISP-EA on
every query type, so embedding addressing is the variant for raw noisy keys, not a strict
upgrade. The oracle ceiling 0.82 is capped by the weak local embedder.)*

## 6. Limitations

**No real model integration.** All experiments are synthetic vectors or a lightweight
char-n-gram hashing embedder. CRISP has not been plugged into a transformer KV cache or a
model's fact store, and has not been tested on a real long-context or QA benchmark
(LongBench, RULER, needle-in-haystack on a real model). The text layer's paraphrase
robustness is lexical, not semantic.

**Identification is not reconstruction.** The headline `recall@1` scores nearest-neighbor
identification within the stored vocabulary, which is easy in high dimension; the honest
fidelity at the headline operating point is cosine ≈ 0.38. Exact content regeneration
would need a value codebook or a learned decoder head, untested at scale.

**The decoder is marginal.** Iterative cancellation gives ≈ 0 gain on clean recall, helps
only under key noise, and hurts under heavy distractors. It is not the source of CRISP's
value, and the strong decoder also requires a key directory; without stored addresses,
only the degraded one-shot mode is available. High-entropy, incompressible values under
uniform queries are capped by information theory at ≈ budget / H(value), and CRISP will
not exceed subset memory there.

**Synthetic scale and a single revision.** Scale is small (d = 256, N ≤ 2048, CPU only);
no multi-hop task was run. The headline win is partly metric-driven (identification in
high dimension), which we mitigate by also reporting fidelity. One revision was applied
per the pre-registered rule, with before/after reported and no further tuning; any single
revision carries a mild risk of overfitting to the diagnostic.

**CRISP-EA is a partial fix.** Embedding addressing only roughly halves the noisy-key gap
to dense VSA and is demonstrated at small synthetic scale; the false-positive collision
cost it should incur did not appear here only because random names are not similar enough
to collide, and would surface with truly similar real entity names.

**LLM-memory readiness.** Until several pieces exist, CRISP should be read as a promising
fixed-budget memory prototype, not an LLM-memory solution. CRISP-EA addresses the brittle
key-string hash of the Phase 2 stress-tests, but only partially. The clear next steps are:
*larger banks evaluated on real entity names* (where the collision/robustness tradeoff of
embedding addressing actually bites); a *value-decoding path* (a codebook or learned
decoder head mapping a recovered vector back to text) for content regeneration rather than
mere identification; and a *real long-context-with-updates benchmark*, scored by exact
answer against strong in-situ baselines. Until those are built and tested, the LLM-memory
framing remains aspirational.

## 7. Conclusion

CRISP is a sparse, decodable superposition for key–value memory under a fixed, sub-linear
budget. Its real contribution is the *sparse-coverage encoding* — a κ-of-M scatter whose
per-cell crosstalk scales with the load ρ = Nκ/M rather than with N, letting one budget
cover many facts and degrade gracefully — together with the *destructive-update algebra*,
which makes overwrites and forgetting an O(κ) first-class operation. A value-codebook decoder turns recovered
vectors into *exact text answers*, so the evaluation is no longer identification-only.
These are the *strongest* evidence in the paper. The component that sounded most novel,
the iterative interference-cancellation decoder, is the *weakest*: marginal on clean
recall, useful only under key noise, harmful under heavy distractors. CRISP is best read
as a *family*, with addressing a *situational* choice rather than a strict upgrade:
**CRISP-v1** (hash) is the default for normalized/resolved keys, where it is at least as
good as embedding addressing on every query type, while **CRISP-EA** (embedding, top-κ
nearest seeded anchors, budget unchanged) is for raw, unresolved noisy keys, where it
roughly doubles noisy-key recall — a mitigation, not a cure, since a dense-superposition
baseline stays more key-noise-robust. We lead with the encoding, the update algebra, and
the exact-answer decoder, and report the decoder and the addressing tradeoff honestly. A
diffusion-based addressing extension (PM-CRISP) was tested to close the remaining noise
gap and did *not* help, so that gap to dense VSA stays open. On a real-text validation,
CRISP *complements retrieval*: it beats vector retrieval decisively at a low budget and on
updates and stale suppression, with a working exact-answer decoder. CRISP is, to be plain,
a fixed-budget, update-aware external fact memory that complements retrieval, not a
solution to all LLM memory. The clear next steps are a semantic embedder in place of the
weak local one (which currently caps the oracle ceiling), larger banks evaluated on real
entity names, and a real long-context-with-updates benchmark scored by exact answer
against strong in-situ baselines — with scaling studies that characterize the load
threshold ρ on real data.

## References

1. Z. Dai et al. Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context. 2019.
2. J. W. Rae et al. Compressive Transformers for Long-Range Sequence Modelling. 2020.
3. A. Bulatov, Y. Kuratov, M. S. Burtsev. Recurrent Memory Transformer. 2022. arXiv:2207.06881.
4. Y. Wu et al. Memorizing Transformers. 2022.
5. A. Gu, T. Dao. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. 2023. arXiv:2312.00752.
6. Y. Huang et al. Advancing Transformer Architecture in Long-Context Large Language Models: A Comprehensive Survey. 2023. arXiv:2311.12351.
7. Z. Zhang et al. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. 2023. arXiv:2306.14048.
8. Y. Li et al. SnapKV: LLM Knows What You Are Looking for Before Generation. 2024. arXiv:2404.14469.
9. Y. Feng et al. Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation. 2024. arXiv:2407.11550.
10. CompressKV. 2025. arXiv:2508.02401.
11. G. Xiao et al. Efficient Streaming Language Models with Attention Sinks. 2023. arXiv:2309.17453.
12. Z. Liu et al. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. 2024. arXiv:2501.19392.
13. J. J. Hopfield. Neural networks and physical systems with emergent collective computational abilities. 1982.
14. D. Krotov, J. J. Hopfield. Dense Associative Memory for Pattern Recognition. 2016.
15. H. Ramsauer et al. Hopfield Networks is All You Need. 2020. arXiv:2008.02217.
16. J. Y.-C. Hu et al. Provably Optimal Memory Capacity for Modern Hopfield Models. 2024. arXiv:2410.23126.
17. T. A. Plate. Holographic Reduced Representations. 1995.
18. P. Kanerva. Hyperdimensional Computing. 2009.
19. D. Kleyko et al. Vector Symbolic Architectures as a Computing Framework. 2021. arXiv:2106.05268.
20. K. L. Clarkson et al. Capacity Analysis of Vector Symbolic Architectures. 2023. arXiv:2301.10352.
21. E. P. Frady, S. J. Kent, B. A. Olshausen, F. T. Sommer. Resonator Networks I. 2020. arXiv:1906.11684.
22. S. J. Kent, E. P. Frady, F. T. Sommer, B. A. Olshausen. Resonator Networks II. 2020. arXiv:2007.03748.
23. B. H. Bloom. Space/Time Trade-offs in Hash Coding with Allowable Errors. 1970.
24. G. Cormode, S. Muthukrishnan. An Improved Data Stream Summary: The Count-Min Sketch. 2005.
25. M. T. Goodrich, M. Mitzenmacher. Invertible Bloom Lookup Tables. 2011.
26. E. Liberty. Simple and Deterministic Matrix Sketching (Frequent Directions). 2013.
27. D. L. Donoho, A. Maleki, A. Montanari. Message-Passing Algorithms for Compressed Sensing. 2009.
28. C. Rush, A. Greig, R. Venkataramanan. Capacity-Achieving Sparse Superposition Codes via Approximate Message Passing Decoding. 2017.
