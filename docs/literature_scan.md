# Literature scan — memory mechanisms for LLM-like systems

*Working notes for a new research project. Scope: how current systems store, compress,
update, and retrieve information, and where there is room for a genuinely new mechanism.
References are real to the best of current knowledge; arXiv IDs/venues should be
re-verified before any paper is published. Several IDs below were confirmed via web search
on 2026-05-27 (marked ✓).*

## A. Long-context / recurrent / compressive transformers
1. **Transformer-XL** (Dai et al., 2019) — segment-level recurrence + relative position; carries a fixed cache of past hidden states. *Gap:* cache is a FIFO of raw states; no principled compression of what to keep.
2. **Compressive Transformer** (Rae et al., 2020) — adds a second, compressed FIFO memory (pooling/conv) behind Transformer-XL's cache. *Gap:* compression is a fixed pooling op, not query- or content-adaptive; no recovery/decoding step.
3. **Recurrent Memory Transformer (RMT)** (Bulatov et al., 2022, arXiv:2207.06881 ✓) — special memory tokens passed between segments. *Gap:* memory is a small fixed set of learned tokens; capacity and interference under many facts not characterized.
4. **Memorizing Transformers** (Wu et al., 2022) — kNN lookup into a large non-differentiable memory of past (key,value) activations. *Gap:* stores everything (linear memory); retrieval is plain kNN; no compression/forgetting mechanism.
5. **HiPPO / S4 / Mamba** (Gu et al., 2020; Gu et al., 2021; Gu & Dao, 2023, arXiv:2312.00752) — state-space models compress history into a fixed continuous state with optimal online polynomial projection (HiPPO). *Gap:* compression target is signal reconstruction, not discrete fact recall under contradiction/distractors; recall of specific stored facts is implicit.
6. **"Elastic Memory" / HiPPO-style online compression** (2026, arXiv:2602.* family) and **logarithmic/scale-invariant context compression** (arXiv:2510.22109) — fixed-size memory via online function approximation. *Gap:* function-approximation view; not an addressable key→value store with explicit interference control.
7. **Survey: Advancing Transformer Architecture in Long-Context LLMs** (arXiv:2311.12351) — taxonomy of recurrence, sparse attention, retrieval, compression. Useful map; confirms the four families.

## B. Retrieval-augmented / external memory
8. **kNN-LM** (Khandelwal et al., 2020) — interpolate LM with nearest-neighbor lookup over a datastore. *Gap:* datastore = all training tokens; no compression/update.
9. **RETRO** (Borgeaud et al., 2022) — chunk-level retrieval into the model. *Gap:* retrieval corpus is static; no online write/forget.
10. **RAG** (Lewis et al., 2020) and the large downstream RAG literature — retrieve documents into the context. *Gap:* a wrapper around a vector index; the "memory" is just a frozen corpus + ANN search; explicitly out of scope here (no new mechanism).
11. **MemGPT** (Packer et al., 2023) — OS-style paging of context in/out of an external store via the LLM itself. *Gap:* orchestration/engineering; the store is a plain DB; no new mathematical memory object.
12. **Larimar** (Das et al., 2024, episodic memory for LLMs) and **EM-LLM** (2024, episodic event segmentation) — attach an episodic memory module. *Gap:* memory is a slot/matrix written by a learned controller; interference and rate–distortion not the focus.
13. **Titans: Learning to Memorize at Test Time** (Behrouz et al., 2024–25) — a neural long-term memory updated at test time by a surprise/gradient signal. *Gap:* memory is an MLP updated by gradient surprise; close in spirit (test-time memory) but a different mechanism (parametric, gradient-written) — a strong related baseline, not the same idea.

## C. KV-cache compression / eviction (very crowded)
14. **H2O (Heavy-Hitter Oracle)** (Zhang et al., 2023, arXiv:2306.14048) — keep recent + high cumulative-attention tokens. *Selection.*
15. **Scissorhands** (Liu et al., 2023) — keep "pivotal" tokens with persistent attention. *Selection.*
16. **SnapKV** (Li et al., 2024, arXiv:2404.14469 ✓; NeurIPS 2024) — keep tokens an observation window attends to. *Selection.*
17. **Ada-KV** (arXiv:2407.11550 ✓), **PyramidKV**, **CompressKV** (arXiv:2508.02401) — adaptive per-head/per-layer budgets. *Selection.*
18. **StreamingLLM / attention sinks** (Xiao et al., 2023, arXiv:2309.17453) — keep first tokens ("sinks") + a sliding window. *Selection + windowing.*
19. **KIVI / KV quantization** (2024; arXiv:2501.19392) — compress KV by low-bit quantization. *Quantization, not restructuring.*
> **Takeaway:** this space is large and almost entirely about *which tokens/heads to keep* (eviction) or *how many bits per entry* (quantization). It is not about *re-encoding many facts into a shared sub-linear structure with a decoder*. A new selection heuristic would be incremental; a new *encoding+decoding* memory object is more open.

## D. Associative memory (the mathematical core)
20. **Hopfield networks** (Hopfield, 1982) and **Dense Associative Memory** (Krotov & Hopfield, 2016) — energy-based attractor memory; higher-order interactions raise capacity.
21. **"Hopfield Networks is All You Need" / Modern Hopfield** (Ramsauer et al., 2020, arXiv:2008.02217) — softmax attention = one-step retrieval of a continuous Hopfield memory; exponential capacity. *Gap:* stores all patterns explicitly → **linear memory in #facts**; no sub-linear compression, no graceful degradation under a fixed bit budget.
22. **Provably Optimal Capacity for Modern Hopfield Models as Spherical Codes** (2024, arXiv:2410.23126 ✓); **Hopfield–Fenchel–Young Networks** (arXiv:2411.08590) — capacity theory via coding/spherical-code arguments. Useful theory; still the "store every pattern" regime.

## E. Distributed / superposition memory (VSA, HDC, resonators)
23. **Holographic Reduced Representations** (Plate, 1995); **MAP** (Gayler, 2003); **Hyperdimensional Computing** (Kanerva, 2009) — bind (⊗) key to value, bundle (+) pairs into one vector; unbind to retrieve. *Gap:* a single dense superposition; crosstalk grows with load.
24. **VSA as a computing framework / surveys** (Kleyko et al., arXiv:2106.05268 ✓; ACM Comput. Surv. 2022) and **Capacity Analysis of VSA** (Clarkson et al., 2023, arXiv:2301.10352 ✓) — quantify how many pairs a superposition holds before recall fails. **Key finding (cited):** at high load (≈1000+ pairs), a *stored* associative memory beats a single dense superposition at equal reliability. → dense superposition is the weak option to beat; a *smarter* superposition is the opening.
25. **Resonator Networks** (Frady, Kent, Olshausen, Sommer, 2020, arXiv:1906.11684 ✓, 2007.03748 ✓) — iterative "search in superposition" to *factor* a composite hypervector into known codebook factors; uses pattern-completion to suppress interference. *Gap:* solves *factorization* of one product against fixed codebooks, not *peeling many sparsely-stored KV pairs* from a shared bank; closest cousin to the decoder idea here and the main thing to differentiate against.
26. **Separating long/short-term memory in HDC** (PMC9869149) — graded/decayed bundling. *Related* to temporal weighting for updates.

## F. Sketching / coding-theory primitives (mathematical toolbox)
27. **Bloom filter** (Bloom, 1970); **Count–Min Sketch** (Cormode & Muthukrishnan, 2005) — sub-linear sketches for sets/frequencies (exact keys).
28. **Invertible Bloom Lookup Tables (IBLT)** (Goodrich & Mitzenmacher, 2011) — sparse key→value sketch; **peeling decoder** recovers all pairs while load < threshold (find a count-1 cell, subtract, repeat). *Gap:* exact discrete keys + checksums; not continuous embeddings/approximate recall.
29. **Frequent Directions** (Liberty, 2013; Ghashami et al., 2016) — deterministic low-rank matrix sketch with spectral error bounds. *Related* for a low-rank value bank.
30. **Approximate Message Passing** (Donoho, Maleki, Montanari, 2009) and **sparse superposition codes** (Barron & Joseph, 2012; Rush et al., 2017) — iterative decoding with interference subtraction; **density evolution / decoding thresholds** (phase transitions). *Toolbox* for an iterative-cancellation decoder over continuous superpositions.
31. **Compressed sensing** (Candès–Tao; Donoho, 2006); **DPP** (Kulesza & Taskar, 2012); **Submodular summarization** (Lin & Bilmes, 2011) — selection/diversity baselines for a "what to keep" comparison.

---

## Gaps identified
- **G1.** KV-cache work compresses by *selection/quantization*, never by re-encoding many facts into a shared, decodable sub-linear structure. (C)
- **G2.** Associative/Hopfield memories are *linear in #facts* (store every pattern); no graceful degradation under a fixed bit budget. (D)
- **G3.** Dense VSA superposition degrades badly at high load and is known to lose to stored memory there; *sparse, decodable* superposition is not explored as an LLM KV memory. (E)
- **G4.** Resonator networks do iterative cleanup but for *factorization against fixed codebooks*, not *peeling of many sparsely-laid KV pairs*. (E)
- **G5.** IBLT-style peeling assumes *exact discrete keys*; no continuous, approximate, embedding-keyed analogue with interference cancellation. (F)
- **G6.** Almost no work treats **updates/contradictions** (overwrite a key's value over a long stream) as a first-class memory-algebra operation with graceful forgetting.

## Shortlisted new directions (5–10)
1. **Sparse-coded superposition KV memory with an iterative interference-cancelling (peeling) decoder** — IBLT-style sparse layout + continuous/approximate recovery + temporal "latest-write-wins" algebra (G3+G4+G5+G6). ← leading option.
2. **Rate–distortion eviction**: keep the subset minimizing expected retrieval distortion under an *estimated query distribution* (online submodular facility location). (overlaps DPP/submodular summarization — weaker novelty).
3. **Leverage-score / coreset memory**: keep high-statistical-leverage facts that span the "knowledge subspace" (CUR/CSSP). (overlaps DPP — weaker).
4. **MDL / predictive-residual memory**: spend budget only on facts not predictable from the rest (surprise). (overlaps Titans' surprise signal).
5. **Destructive-update superposition**: an algebra where overwriting a key cancels its stale binding, giving built-in forgetting + contradiction handling (a component of #1).
6. **Phase-transition diagnostics for memory**: characterize the load→recall "cliff" of any memory as a coding-theory threshold (a method-agnostic evaluation contribution).
7. **Two-tier key-directory + compressed value bank**: keep cheap keys exactly, compress expensive values via #1 (realistic for KV caches).

The strongest combination of mathematical interest, under-exploration, local testability, and clear baselines is **#1 (+5, +7 as components)** — pursued in `novelty_pressure_test.md`.

Sources (web-verified subset): arXiv:2404.14469, 2407.11550, 2508.02401, 2410.23126, 2411.08590, 2207.06881, 2602.11212, 2510.22109, 2311.12351, 2106.05268, 2301.10352, 1906.11684, 2007.03748; IBLT (Goodrich & Mitzenmacher, 2011); Ramsauer et al. (2020) arXiv:2008.02217.
