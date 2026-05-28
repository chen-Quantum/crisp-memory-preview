# Real-text validation plan (CRISP-EA + value decoder)

*The last validation step before any publication. Goal: does CRISP-EA still look promising on
realistic text-like facts (real-ish names, aliases, updates, contradictions) **with exact text
answer decoding** — i.e., is it credible as an **external episodic / fact memory under a fixed
budget**? This is NOT a claim of a solved LLM-memory system.*

## Phase-1 audit (confirmed)
- **CRISP-EA is the main method**; **PM-CRISP is only a documented negative** experiment (across
  `results_report.md`, `crisp_x_results.md`, public docs).
- **v1 & EA pass self-tests** (4/4). **No value leakage:** `decode_amp` returns `(keyid, vhat)`
  and decodes from keys + bank + weights only; the stored value `f[2]` is used only at write/update.
- **Remaining big weaknesses (what this phase targets):** facts are synthetic random vectors;
  evaluation is *identification* not *exact text decoding*; no real-text benchmark; the local
  embedder is weak (char-n-gram lexical, not semantic).

## Embedder decision (conservative)
`sentence-transformers` is **not installed**; installing it + a model is a non-trivial network
download. Per the priority rule, decide conservatively → **use the existing sklearn
HashingVectorizer(char 3–5-grams) + random projection embedder, explicitly labelled WEAK/LOCAL.**
Consequence (honest): lexical similarity only — typos/paraphrases that share characters land
near; **aliases that don't share characters (e.g. "NYU" ↔ "New York University") will NOT be
embedding-near**, so all embedding methods fail such aliases unless handled by explicit
alias-links. We test both and report this as a key caveat (a real semantic embedder is future work).

## Phase 2 — realistic text fact tasks (public-safe, generated; no private data/APIs)
Entities across types (people, cities, universities, companies, projects, courses, meetings,
preferences) with attributes/values; templated sentences. Include: aliases (alias→canonical
links), updates (value changes over a timeline; track stale values), distractors,
similar-but-distinct entity names, optional 2-hop facts. Save `data/real_text_facts.jsonl`,
`data/real_text_queries.jsonl` with query types: exact, paraphrase, typo, alias, update, stale.

## Phase 3 — value decoder (codebook NN → exact text)  ← the crucial upgrade
Maintain a **value codebook**: distinct value strings ↔ value vectors. Decode a recovered value
vector by **nearest-neighbour to the codebook → value ID → exact text**. Report SEPARATELY:
`recall@1` (identification), `cosine_fidelity`, **`exact_answer_accuracy`** (decoded text == gold),
`stale_answer_rate` (decoded text == an outdated value), `wrong_entity_collision_rate` (decoded
text == a different entity's value). This stops the project relying only on vector identification.

## Phase 5 — baselines (no strawmen)
CRISP-EA, CRISP-v1, dense VSA, vector retrieval, **vector retrieval + summary buffer**,
sliding window, reservoir, summary memory, oracle/full memory.

## Phase 6 — sweep (~500–1500 configs)
Tasks/knobs: {exact, alias, typo, paraphrase, updates, stale, distractors, similar-entity,
budget-pressure} × budget_ratio {0.1, 0.25, 0.5} × {methods above} × seeds {0,1,2}, + a few
load/latency points. Save `results/raw/real_text.csv`, `results/processed/real_text_summary.csv`,
figures, and `docs/real_text_results.md`. Deterministic, resumable.

## Metrics
recall@1, cosine_fidelity, **exact_answer_accuracy**, stale_answer_rate, wrong_entity_collision_rate,
update_accuracy, alias_recall, typo_recall, paraphrase_recall, mem_bytes, query_time, write_time.

## Phase 9 — decision rule (pre-registered)
Answer honestly: (1) does CRISP-EA beat/complement vector retrieval? (2) better on updates/stale?
(3) does exact-answer decoding work enough for a preview? (4) survives aliases/typos/paraphrases?
(5) fails on similar-entity collisions? (6) publishable now?
- Clear value on updates/stale + acceptable exact decoding → prepare public release.
- Vector retrieval beats it everywhere → publish only as honest limited prototype, or stop.
- Mixed → frame CRISP-EA as a **fixed-budget, update-aware memory that complements retrieval**, not replaces it.

No physics/metaphor. No push/repo/website. Stop and report at the end.
