# Method overview — CRISP (high level)

CRISP is a fixed-budget key→value memory. It sits between two extremes: *store everything*
(exact but memory grows linearly with the number of facts) and *dense superposition* (one
vector for all facts, but crosstalk grows with load and recall collapses).

## Objects
- Keys and values are unit vectors in $\mathbb R^d$.
- A **bank** of $M$ cells, each a $d$-vector; total budget $Md$ floats, with $M \ll N$.
- **Binding** $\circledast$ = circular convolution (holographic reduced representations), with
  an approximate inverse for unbinding.
- A **sparse layout**: each fact occupies $\kappa$ of the $M$ cells. Cell selection has two
  variants (a **situational** choice, per real-text validation): **CRISP-v1 (hash)** addresses by
  the key id — best when keys are **normalized/resolved** (the common case); **CRISP-EA
  (embedding)** addresses by the **key embedding** (top-$\kappa$ nearest seeded anchors) — useful
  only for **raw, unresolved** noisy keys, at some collision-noise cost. Anchors are seeded and
  regenerable (no extra stored budget). The robust, addressing-independent contribution is the
  fixed-budget sparse superposition + destructive updates.

## Operations
- **Write** $(k,v)$: add the bound pair $k\circledast v$ to the fact's $\kappa$ cells.
- **Update** $(k, v_\text{new})$ — *destructive*: subtract the old binding and add the new one,
  so the latest value dominates and stale values cancel. Optional global **decay** for forgetting.
- **Retrieve** $(q)$: unbind $q$ from its $\kappa$ cells and average (1-shot); optionally run a
  few rounds of **iterative interference cancellation** (explain the bank with current
  estimates, subtract the residual, repeat) using the key directory.

## Why it can help
Sparsity means each cell mixes only $\rho = N\kappa/M$ facts, not all $N$ — far less crosstalk
than dense superposition. The memory is **sub-linear** ($M \ll N$) and degrades **gracefully**.
Updates are $O(\kappa)$ vector edits with built-in contradiction handling.

## Honest scope
- `recall@1` here means *identifying* the correct value within the stored vocabulary
  (easy in high dimension); the raw reconstruction fidelity is modest (cosine ≈ 0.38).
- The iterative-cancellation decoder — the most novel-sounding part — turned out **marginal on
  clean recall**; it helps under key-noise and can hurt under heavy distractors. The empirical
  value of CRISP is the **sparse-coverage encoding** and the **destructive-update algebra**.
- **CRISP-EA** (embedding addressing) roughly *doubles* noisy-key recall over the hash-addressed
  v1, but does **not** match a dense-superposition baseline on key noise — a *partial* fix shown
  at small scale, at ~+50% write cost.
- This is a controlled-scale prototype (synthetic vectors + a lightweight local text embedder),
  **not** an LLM/KV-cache integration. See the project's `docs/limitations.md`.
