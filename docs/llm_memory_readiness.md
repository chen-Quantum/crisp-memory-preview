# LLM-memory readiness — CRISP

*Honest answer to: how far is CRISP from being a real LLM memory mechanism, not just a
controlled synthetic/vector result? Written before claiming any LLM-memory relevance.*

## TL;DR
CRISP is, today, a **controlled-scale prototype of a sub-linear key→value store with
destructive updates**. Its evidence is strong on *coverage* and *stale-suppression under
load*, weak on the *cancellation decoder*, and **untested on a real LLM or real text
benchmark**. The most natural deployment is an **external episodic / fact memory**, not a
drop-in KV-cache layer. Several concrete things must be built and tested before any
LLM-memory claim is warranted.

## 1. What would be needed to plug CRISP into a real LLM?
1. **An embedder** for keys and values — the LLM's own hidden states, or a sentence encoder.
   (The current prototype uses a char-n-gram hashing embedder, a placeholder.)
2. **A value-decoding path.** CRISP recovers a *noisy* value vector (fidelity ≈ 0.38);
   today it only *identifies* the value within a known vocabulary. Real use needs either a
   **value codebook** (quantize values, snap recovered vector → atom → stored text) or a
   **learned decoder** (vector → text). Neither is validated at scale.
3. **Noise-robust addressing.** CRISP-v1 addresses cells by **hashing the key-id string**, so a
   paraphrased/typo'd query key misses. **Update — CRISP-EA (Phase 3)** now addresses cells by
   the **key embedding** (top-κ nearest seeded anchors); this roughly **doubles** noisy-key
   recall (0.27→0.53 at 10% noise) but still trails dense-vector addressing (0.87) — a *partial*
   fix at small scale. Larger banks and a stronger/learned embedder are likely needed to close the gap.
4. **An online budget/load controller.** The decodable regime is governed by ρ = Nκ/M; a real
   stream needs eviction/decay policy to keep ρ in range.

## 2. KV-cache method, external memory, or fact-store?
- **Not a clean KV-cache method.** Transformer KV caches are addressed by attention over
  positions/content inside the model; CRISP addresses by explicit discrete key-ids and decodes
  with iterative cancellation — a poor match for in-attention use, and our decoder is marginal anyway.
- **Best fit: an external episodic / fact-store memory** the model reads and writes — a
  compressed alternative to a vector DB + summary buffer, with first-class **updates and
  forgetting** (its genuine differentiator). It could also serve as a compressed *value* bank
  behind a normal key directory (two-tier).

## 3. Interface it would expose
```
write(key_id, key_emb, value_emb)         # add / overwrite a fact
update(key_id, value_emb)                  # destructive: latest dominates, stale fades
decay(rate)                                # graceful forgetting
query(query_emb | key_id) -> value_emb     # then decode/identify -> text
stats() -> {load ρ, budget, mem_bytes}
```
Plus a canonicalizer (text key → stable key_id / embedding) and a value decoder (vector → text).

## 4. What breaks under real text (observed / expected)
- **Addressing brittleness (observed in Phase 2):** hash-by-key-string fails when the query key
  differs from the stored key (typos, paraphrase, abbreviation); embedding-similarity retrieval
  (a baseline) is more robust here. CRISP needs embedding addressing for real text.
- **Open-vocabulary values:** identification assumes a candidate set; real answers are
  open-ended, so the ≈0.38 fidelity is not yet enough to *generate* the value.
- **Multi-hop compounding:** chained retrieval compounds the per-hop noise (2-hop accuracy drops).
- **Correlated/structured real facts** differ from the synthetic near-orthogonal vectors that
  make high-$d$ identification easy — the headline coverage number may shrink on real embeddings.

## 5. Next real benchmark
A **long-context fact-tracking-with-updates** evaluation on real text, scored by exact answer:
- synthetic-but-textual "facts over a timeline with contradictions" at larger scale and with a
  real sentence embedder, then an established suite (e.g., needle-in-haystack with updates,
  multi-session dialogue memory, RULER-style tasks), against **strong in-situ baselines**:
  SnapKV/H2O (KV-cache), a vector store + summary buffer (external memory), and a recurrent/Titans-style memory.
- Primary metrics: exact-answer accuracy, stale/contradiction handling, memory bytes, latency.

## 6. What is still missing before claiming LLM-memory relevance
- [~] **Value decoder implemented** (codebook NN → exact text; works, exact-answer accuracy ≈
      recall@1). Still needs a real **semantic** embedder — the current char-n-gram embedder is
      weak/lexical (oracle ceiling ≈ 0.82, and character-disjoint aliases fail).
- [~] Embedding-based addressing — **implemented (CRISP-EA)**; gives *partial* noise robustness,
      not yet matching dense-vector addressing at scale.
- [~] Real-text validation done **at small scale** (CRISP *complements* vector retrieval — wins
      at low budget + on updates/stale; on a resolved-key pipeline **v1 (hash) ≥ EA**). Still
      needs a **real** long-context / updates benchmark vs strong in-situ baselines.
- [ ] Scaling study on real embeddings (does the coverage advantage survive non-orthogonality?).
- [ ] A decision on the cancellation decoder (it is currently marginal — keep only if a real
      regime shows it helps, e.g. noisy embeddings; otherwise drop it and ship the 1-shot + update algebra).

**Until these exist, CRISP should be described as a promising fixed-budget memory prototype
with controlled evidence — not an LLM-memory solution.**
