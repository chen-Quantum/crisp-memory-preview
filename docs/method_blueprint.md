# Method blueprint — CRISP

**CRISP — Cancellation-based Recall In Sparse suPerposition.**
A training-free, fixed-budget key→value memory for LLM-like systems. Working name;
positioned as a *prototype* with *controlled evidence*, not a finished system.

> CRISP does not claim to beat attention or to be state of the art. It is a new *encoding*
> of many facts into a sub-linear, decodable structure, with controlled hypotheses about
> when it helps and when it does not.

## 1. Motivation
Two dominant memory encodings sit at opposite extremes:
- **Store-everything** (Hopfield / kNN / KV cache): exact recall, but **memory grows
  linearly** with the number of facts $N$.
- **Dense superposition** (VSA/HDC): one fixed vector holds all pairs, but **crosstalk
  grows with $N$** and recall collapses at high load (known to lose to stored memory).

CRISP asks: with a **fixed budget** much smaller than $N$, can a *sparse, decodable*
superposition recover **many** facts approximately — degrading **gracefully** — and support
**updates/contradictions** as a first-class operation? The tools are borrowed from
coding theory (IBLT peeling), sparse recovery (AMP-style interference cancellation), and
VSA binding; the combination targets gaps G3–G6 in the literature scan.

## 2. Mathematical objects
- Embedding dimension $d$. Keys $k_i\in\mathbb R^d$, values $v_i\in\mathbb R^d$ (unit norm).
- A stream of facts $(k_i,v_i)$, $i=1..N$; some keys are **overwritten** (updates).
- **Memory bank** $C=(c_1,\dots,c_M)$, $c_m\in\mathbb R^d$. Budget $=Md$ floats, with $M\ll N$.
- **Binding** $\circledast$: circular convolution (HRR), $k\circledast v=\mathcal F^{-1}(\mathcal F(k)\odot\mathcal F(v))$, with approximate inverse (involution) $k^{\dagger}$ s.t. $k^{\dagger}\circledast(k\circledast v)\approx v$ for random unit $k$.
- **Sparse layout**: $\kappa$ fixed hash functions assign fact $i$ to cells $S_i=\{h_1(k_i),\dots,h_\kappa(k_i)\}\subset\{1..M\}$, $|S_i|=\kappa\ll M$.
- Optional per-fact **write weight** $w_i>0$ (recency/confidence) and global **decay** $\lambda\in[0,1)$.
- Optional **key directory** $\mathcal K=\{k_i\}$ (two-tier: keep cheap keys, compress expensive values) — enables the strongest decoder.

## 3. Algorithm

```
WRITE(k, v, w):                     # insert / append a fact
  for m in S(k):  c_m += w * (k ⊛ v)
  # update overwrites a key:
UPDATE(k, v_new, w_new):
  v_old = RETRIEVE(k)               # estimate current value
  for m in S(k):  c_m += (k ⊛ (w_new*v_new − w_old*v_old))   # destructive write
DECAY():                            # optional global forgetting
  for m: c_m *= (1 − λ)

RETRIEVE_1SHOT(q):                  # cheap, query-driven, no cancellation
  return normalize( (1/κ) * Σ_{m in S(q)}  q† ⊛ c_m )

DECODE_AMP(C, K, T):                # iterative interference cancellation (peeling)
  v̂_i ← 0  for all i in K
  repeat T times:
     Ĉ_m ← Σ_{i: m in S_i} w_i (k_i ⊛ v̂_i)        # reconstruct bank from estimates
     R   ← C − Ĉ                                   # residual (unexplained crosstalk)
     for i in K (optionally confidence-ordered):
        v̂_i ← project( v̂_i + (1/κ) Σ_{m in S_i} k_i† ⊛ R_m )
        # project = normalize, or snap to nearest value-codebook atom (discrete mode)
  return {v̂_i}
```

- **Peeling (discrete-value mode):** order facts by estimate confidence (margin to the
  codebook); decode the most confident, subtract its exact contribution from $C$, repeat —
  the continuous analogue of IBLT's "count-1 cell" peeling.
- **Query-driven mode:** to answer a single query $q$ with a key directory, run `DECODE_AMP`
  but only read out $\hat v$ for $q$; the cancellation uses other facts' current estimates
  to clean $q$'s cells.

## 4. Learned vs fixed
- **Core = training-free:** binding (FFT), hashing (fixed random), decoding (linear +
  iterations). Only hyperparameters $\{d,M,\kappa,T,\lambda,w\}$.
- **Optional learned ablations (not the core):** (i) a small **value codebook** (k-means on
  values) to enable discrete peeling; (ii) a **surprise gate** for $w_i$; (iii) learned hash/
  role vectors. Each is an ablation to isolate its contribution.

## 5. Complexity
| Op | Time | Memory |
|---|---|---|
| Write/update | $O(\kappa\,d\log d)$ | — |
| Bank | — | $O(Md)$, fixed, sub-linear in $N$ |
| `RETRIEVE_1SHOT` | $O(\kappa\,d\log d)$ | — |
| `DECODE_AMP` (T rounds, all N) | $O(T\,N\kappa\,d\log d)$ | $O(Md+Nd)$ |
| store-all baseline | $O(Nd)$ mem | $O(Nd)$ |
| dense VSA | $O(d)$ mem, $O(N)$ crosstalk | $O(d)$ |

Per-cell crosstalk mixes $\approx N\kappa/M$ facts (not all $N$): the **load** parameter
$\rho = N\kappa/M$ governs a decoding threshold (density-evolution style).

## 6. Why it might help
1. **Sparsity lowers crosstalk:** each cell mixes $\rho=N\kappa/M$ facts, not $N$.
2. **Cancellation removes residual crosstalk** using other facts' estimates (AMP/peeling),
   pushing the decodable-load threshold higher than dense superposition.
3. **Sub-linear memory** ($M\ll N$) with **graceful degradation** instead of a hard miss.
4. **Updates/contradictions are O($\kappa$)** vector subtractions; latest write dominates,
   stale fades (built-in, not a bolt-on).

## 7. When it should fail (honest)
- High-entropy, incompressible values + uniform queries → info-theoretic cap at
  $\approx \text{budget}/H(v)$; no win over subset memory.
- Load far above threshold ($\rho$ too large) → decoder stalls / diverges.
- No key directory + need exact single-shot recall → only the degraded 1-shot mode.
- Values not low-rank/codebook-structured and continuous peeling can't lock on.

## 8. Baselines (no strawmen)
1. **Subset/eviction**: store $B=\lfloor \text{budget}/(2d)\rfloor$ exact pairs — recency
   (sliding window), heavy-hitter (H2O-style by query frequency), random.
2. **Dense VSA superposition** (one $\dim=\text{budget}$ vector).
3. **Stored-pair associative memory / modern-Hopfield** at the same budget (softmax recall).
4. **Random-projection / Count-Sketch value bank** (linear sketch, no binding/peeling).
5. **CRISP-1shot** (no cancellation) — isolates the decoder.
6. **Oracle**: exact recall of all facts (unbounded memory) — upper bound.

## 9. Testable hypotheses
- **H1 graceful degradation:** CRISP recall–vs–load knee is higher than dense VSA at equal budget.
- **H2 peeling matters (core ablation):** CRISP-AMP > CRISP-1shot; gap grows with load.
- **H3 crossover:** at high load + fixed budget, CRISP mean-recall > subset memory; at low
  load subset wins (report the crossover honestly).
- **H4 updates:** on overwrite streams, CRISP returns the latest value with higher accuracy
  and lower stale-leakage than append/summary memory.
- **H5 robustness:** graceful degradation under distractor density / key noise; cancellation
  helps most here.
- **H6 cost:** measured write/query time + memory match the $O(\cdot)$ table.

**Falsifiers / revision rule:** if **H2 fails**, the central mechanism is dead → one revision
(discrete-codebook peeling, or retune $\kappa,M$); if still dead, report negative and pivot
the story to **H4** (the update/forgetting algebra), where superposition's algebra — not the
decoder — is the contribution. Do not endlessly tune.

## 10. Smallest convincing experiment (first to run)
Synthetic associative recall: $N$ random unit (key,value) pairs, fixed float budget $F$.
Sweep $N$ (load), $\kappa$, $F$, seed. Metric: mean top-1 value recall + cosine over all
keys. **Decision plot:** recall vs load for {CRISP-AMP, CRISP-1shot, dense VSA, subset,
oracle} at equal $F$. If H1+H2 hold and H3 crosses, proceed to the full plan
(`experiment_plan.md`); else trigger the revision rule.
