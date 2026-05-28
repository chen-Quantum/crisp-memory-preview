# Limitations

CRISP is a prototype with controlled evidence; the headline results are honest but small in scale, and a real LLM integration is still missing. The four areas below are where the current numbers should be read with care.

## Scale and embeddings

The benchmark uses 109 canonical facts plus 33 alias links and a 256-dimensional embedding space, run on a single CPU. The text embedder is a char-n-gram hashing + random projection: lexical only, with no semantic notion of similarity. This caps absolute accuracy, since the oracle given the same embedder reaches only 0.82. Character-disjoint aliases such as *NYU* and *New York University* cannot be resolved by embedding similarity at this layer; the benchmark handles them through an explicit alias map. Replacing the embedder with a learned semantic encoder is the most useful next step.

## Decoding and exact answers

Identification (recall@1 against the value vocabulary) is a comparatively easy metric in high dimension, because random value vectors are nearly orthogonal. Raw reconstruction fidelity at the headline operating point is around 0.38 cosine. To produce exact text answers we map the recovered vector through a value codebook (nearest neighbour against stored value strings); this works in the preview, but for open-vocabulary regeneration a learned decoder head would be needed. The iterative interference-cancellation decoder is only marginally useful on clean recall and can hurt under heavy distractor mass; the dependable component is sparse-superposition coverage with one-shot lookup.

## Model integration and benchmarks

CRISP has not been plugged into a real LLM. It is not a KV-cache replacement: transformer caches are addressed by attention over positions and content, while CRISP uses explicit discrete keys and decodes through a directory. The natural fit is an external fact / episodic memory the model reads and writes via a normalisation layer. A long-context fact-tracking benchmark with contradictions, evaluated against in-situ baselines such as H2O or SnapKV and a recurrent / Titans-style memory, is the validation we have not yet run.

## Addressing and collisions

Hash addressing (CRISP-v1) is exact and collision-free when keys are normalised; embedding addressing (CRISP-EA) is robust to raw noisy keys but adds collision noise when keys are already resolved. The real-text benchmark resolves queries to a canonical key before addressing, which is why CRISP-v1 beats EA on every type there. EA's regime is the raw noisy-key setting (Phase 2 of the project). Similar-name entities can still collide for any practical method; CRISP-v1 holds the best collision rate (0.20) among practical baselines on this benchmark, though only the oracle reaches the floor at 0.19. An earlier attempt to do better via Perona–Malik diffusion addressing (PM-CRISP) failed; the writeup is in `docs/crisp_x_results.md`.
