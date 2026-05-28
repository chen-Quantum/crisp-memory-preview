# Method overview

CRISP sits between two extremes for key→value memory. Storing one entry per fact is exact but uses memory linear in the number of facts. Bundling everything into a single dense superposition is sub-linear but loses to crosstalk as load grows. CRISP keeps the sub-linear footprint of a superposition and uses a sparse layout that bounds the interference between facts.

## Storage

Keys and values are unit vectors in $\mathbb{R}^d$. The memory is a bank of $M$ cells, each itself a $d$-dimensional vector, for a total budget of $Md$ floats with $M \ll N$. Each fact $(k, v)$ is bound by circular convolution $k \circledast v$ (a holographic reduced representation), and the resulting $d$-vector is added into $\kappa$ of the $M$ cells. The $\kappa$ cells are picked by an addressing function on the key. Because each cell receives contributions from only $\rho = N\kappa/M$ facts on average, crosstalk is far below a dense superposition at the same budget.

## Retrieval and decoding

A query key $q$ selects the same $\kappa$ cells, unbinds $q$ from each, and averages the $\kappa$ candidate values. A few optional rounds of iterative interference cancellation can refine the estimate by explaining the bank with the current best guesses and subtracting the residual. The recovered vector is mapped to an exact text answer through a value codebook (nearest neighbour against the stored value strings).

## Updates and forgetting

Writes are destructive. To overwrite a key's value, CRISP subtracts the previous binding and adds the new one, so the latest value dominates and the stale binding cancels at every cell it occupies. A global decay term, if enabled, multiplies the bank by a factor below one between writes for graceful forgetting.

## Addressing variants

Two variants live in the same code path. **CRISP-v1** picks the $\kappa$ cells by hashing the key identifier; this is exact and collision-free when keys are normalised. **CRISP-EA** picks the $\kappa$ cells as the $\kappa$ nearest seeded anchors to the key embedding; this is robust to raw noisy keys but introduces some collision noise when keys would already have hashed to the right cells. Anchors are seeded and regenerable, so they consume no memory budget.

The real-text validation makes the trade-off concrete: with an alias / normalisation layer in place (the realistic setting), hash addressing is the better default, and embedding addressing earns its keep only when the input keys are raw and unresolved.

## Costs and what the decoder actually does

A write is $O(\kappa d)$ on top of the binding; a query is $O(\kappa d)$ for the lookup plus the cost of any cancellation rounds. The interference-cancellation decoder is only marginally useful on clean recall: sparse coverage already pushes one-shot identification near the ceiling in high dimensions. The decoder matters under key noise and under query paraphrase, where it lets CRISP route through the canonical key directory; it can hurt when distractor mass dominates. The dependable part of CRISP is the sparse-superposition encoding together with the destructive-update algebra, not the iterative decoder.
