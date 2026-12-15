"""CRISP memory bank — pure NumPy, vectorized implementation."""
from hashlib import blake2b

import numpy as np
from numpy.fft import rfft, irfft, rfft2, irfft2


# ---------------------------------------------------------------------------
# Low-level binding primitives (scalar, for write/update)
# ---------------------------------------------------------------------------

def _bind(k: np.ndarray, v: np.ndarray, d: int) -> np.ndarray:
    """
    Circular convolution (HRR binding) with Fourier-domain key normalization.
    Normalizing |FFT(k)[f]| = 1 ensures exact inverse: unbind(k, bind(k,v)) = v.
    """
    Fk = rfft(k)
    Fk_norm = Fk / (np.abs(Fk) + 1e-30)
    Fv = rfft(v)
    return irfft(Fk_norm * Fv, n=d)


def _unbind(k: np.ndarray, m: np.ndarray, d: int) -> np.ndarray:
    """Unbind: apply conjugate normalized inverse of k to m."""
    Fk = rfft(k)
    Fk_inv = np.conj(Fk) / (np.abs(Fk) + 1e-30)
    Fm = rfft(m)
    return irfft(Fk_inv * Fm, n=d)


def _inv_key(k: np.ndarray, d: int) -> np.ndarray:
    """Involution: circular reversal.  inv(k)[t] = k[(-t) mod d]."""
    inv = np.empty(d, dtype=np.float64)
    inv[0] = k[0]
    inv[1:] = k[d - 1:0:-1]
    return inv


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + eps)


def _normalize_rows(V: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize each row of a 2D array."""
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return V / (n + eps)


def _stable_hash(keyid: str, j: int, salt: int, M: int) -> int:
    """Deterministic cell index from key-id string."""
    # Python salts hash(str) independently in each interpreter.
    data = f"{salt}:{j}:{keyid}".encode("utf-8")
    return int.from_bytes(blake2b(data, digest_size=8).digest(), "big") % M


def _cells_for_key(keyid: str, kappa: int, M: int, salt: int = 42) -> list:
    """Return kappa DISTINCT cell indices for a given key-id."""
    cells = []
    seen = set()
    j = 0
    attempts = 0
    while len(cells) < kappa and attempts < kappa * 100:
        c = _stable_hash(keyid, j, salt, M)
        j += 1
        attempts += 1
        if c not in seen:
            seen.add(c)
            cells.append(c)
    if len(cells) < kappa:
        for extra in range(M):
            if extra not in seen:
                seen.add(extra)
                cells.append(extra)
            if len(cells) == kappa:
                break
    return cells


# ---------------------------------------------------------------------------
# Vectorized batch operations
# ---------------------------------------------------------------------------

def _batch_bind(K: np.ndarray, V: np.ndarray, d: int) -> np.ndarray:
    """
    Batched bind: K (N, d), V (N, d) -> B (N, d).
    Bind each row of K with the corresponding row of V.
    """
    FK = rfft(K, axis=1)                   # (N, d//2+1)
    FK_norm = FK / (np.abs(FK) + 1e-30)
    FV = rfft(V, axis=1)
    return irfft(FK_norm * FV, n=d, axis=1)


def _batch_unbind(K: np.ndarray, M_vecs: np.ndarray, d: int) -> np.ndarray:
    """
    Batched unbind: K (N, d), M_vecs (N, d) -> result (N, d).
    """
    FK = rfft(K, axis=1)
    FK_inv = np.conj(FK) / (np.abs(FK) + 1e-30)
    FM = rfft(M_vecs, axis=1)
    return irfft(FK_inv * FM, n=d, axis=1)


def _batch_unbind_from_cells(
    K: np.ndarray,        # (N, d)
    cell_matrix: np.ndarray,  # (N, kappa) cell indices
    C: np.ndarray,        # (M, d)
    d: int,
    kappa: int,
) -> np.ndarray:
    """
    For each fact i, unbind K[i] from each of its kappa cells and average.
    Returns (N, d).
    """
    N = K.shape[0]
    FK = rfft(K, axis=1)                           # (N, d//2+1)
    FK_inv = np.conj(FK) / (np.abs(FK) + 1e-30)   # (N, d//2+1)

    # Gather cell vectors: (N, kappa, d)
    cells_flat = cell_matrix.ravel()               # (N*kappa,)
    C_gathered = C[cells_flat].reshape(N, kappa, d)  # (N, kappa, d)

    # Mean across kappa dimension -> (N, d)
    C_mean = C_gathered.mean(axis=1)

    # Unbind
    FC_mean = rfft(C_mean, axis=1)
    return irfft(FK_inv * FC_mean, n=d, axis=1)


# ---------------------------------------------------------------------------
# CRISP class
# ---------------------------------------------------------------------------

class CRISP:
    """
    CRISP memory bank — vectorized implementation.

    Parameters
    ----------
    d : int
        Embedding dimension.
    budget_floats : int
        Cell bank float budget. M = max(kappa + 1, floor(budget_floats / d)).
    kappa : int
        Number of distinct cells per fact.
    T : int
        Number of AMP decoder rounds (0 = pure 1-shot mode).
    lam : float
        Global decay coefficient (0 = no decay).
    use_cancellation : bool
        If True, query uses decode_amp when key is in directory.
    destructive_update : bool
        If True, UPDATE subtracts old estimate before writing new value.
    discrete_codebook : bool
        If True, snap value estimates to nearest codebook atom each AMP round.
    addressing : str
        Cell-selection mode: "hash" (v1 default), "embedding" (CRISP-EA),
        "hybrid" (ceil(kappa/2) hash + floor(kappa/2) embedding), or
        "pm" (Perona-Malik anisotropic diffusion canonicalization + embedding).
        Hash mode uses deterministic BLAKE2b cell indices.
    n_probe : int
        Extra anchor probes in embedding/hybrid mode (0 = off).
        Includes next n_probe anchors beyond top-kappa if their margin is small.
    anchor_seed : int
        RNG seed for anchor vectors A (M x d).  Anchors are deterministic from
        this seed. Only the cell bank C is counted in mem_bytes().
    pm_neighbors : int
        (PM mode only) k-NN graph degree for PM diffusion graph.
    pm_iters : int
        (PM mode only) Number of PM diffusion iterations per write/query.
    pm_lambda : float
        (PM mode only) Diffusion step size (conductance-weighted).
    pm_K : float or None
        (PM mode only) Conductance scale; None = median kNN distance.
    """

    def __init__(
        self,
        d: int = 256,
        budget_floats: int = 0,
        kappa: int = 3,
        T: int = 4,
        lam: float = 0.0,
        use_cancellation: bool = True,
        destructive_update: bool = True,
        discrete_codebook: bool = False,
        addressing: str = "hash",
        n_probe: int = 0,
        anchor_seed: int = 1234,
        pm_neighbors: int = 8,
        pm_iters: int = 4,
        pm_lambda: float = 0.25,
        pm_K: float = None,
    ):
        self.d = d
        self.kappa = kappa
        self.T = T
        self.lam = lam
        self.use_cancellation = use_cancellation
        self.destructive_update = destructive_update
        self.discrete_codebook = discrete_codebook
        self.addressing = addressing
        self.n_probe = n_probe
        self.anchor_seed = anchor_seed
        self.pm_neighbors = pm_neighbors
        self.pm_iters = pm_iters
        self.pm_lambda = pm_lambda
        self.pm_K = pm_K

        self.M = max(kappa + 1, budget_floats // d)
        self.C = np.zeros((self.M, d), dtype=np.float64)

        # Anchor matrix A (M, d) — built lazily when addressing != "hash".
        # Anchors are seeded random unit vectors; they are NOT counted in mem_bytes()
        # because they are regenerable from anchor_seed (like a hash function).
        # The bank budget excludes the directory, retained vectors and caches.
        self._A: np.ndarray | None = None

        # Key directory: keyid -> fact_index
        self._key_dir: dict = {}
        # List of [keyid, key_vec, value_vec, weight]
        self._facts: list = []
        # Codebook atoms (optional)
        self.value_codebook: np.ndarray | None = None

        # Cached precomputed FFTs (invalidated on write)
        self._cache_valid = False
        self._FK_inv_cache: np.ndarray | None = None   # (N, d//2+1)
        self._FK_norm_cache: np.ndarray | None = None  # (N, d//2+1)
        self._cell_matrix_cache: np.ndarray | None = None  # (N, kappa)
        # Cache for decode_amp results (invalidated on write)
        self._amp_cache: list | None = None  # list of (keyid, vhat)
        self._amp_cache_valid = False
        # PM mode: canonical key cache (invalidated on write)
        # Maps keyid -> canonical (diffused) unit key vector.
        # Built lazily over ALL stored keys after each write (batch canonicalization).
        # Limitation: the graph is built over stored keys at write time, not fully online.
        # A key written when the graph has few stored neighbors may get a suboptimal
        # canonical position until more neighbors are added in subsequent writes.
        self._pm_canonical: dict = {}   # keyid -> canonical_vec (unit norm)
        self._pm_canonical_valid = False

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def _invalidate_cache(self):
        self._cache_valid = False
        self._amp_cache_valid = False
        self._amp_cache = None
        self._pm_canonical_valid = False
        self._pm_canonical = {}

    # ------------------------------------------------------------------
    # Anchor management (embedding / hybrid addressing)
    # ------------------------------------------------------------------

    def _ensure_anchors(self):
        """Build anchor matrix A (M, d) lazily from anchor_seed.

        Anchors are seeded random unit vectors and are NOT counted in
        mem_bytes() — they are regenerable from anchor_seed, exactly
        like a hash function.  Only the bank C counts toward the budget.
        """
        if self._A is None:
            rng = np.random.default_rng(self.anchor_seed)
            A = rng.standard_normal((self.M, self.d))
            norms = np.linalg.norm(A, axis=1, keepdims=True)
            self._A = A / (norms + 1e-12)

    def _cells_for_vec(self, key_vec: np.ndarray) -> list:
        """Return kappa distinct cell indices using embedding cosine similarity.

        Selects top-kappa anchor indices by cosine(A_m, key_vec).
        If n_probe > 0, also include the next n_probe anchors (multi-probe).
        """
        self._ensure_anchors()
        sims = self._A @ key_vec          # (M,)
        n_take = self.kappa + self.n_probe
        # Partial sort: indices of top n_take (descending)
        if n_take >= self.M:
            order = np.argsort(-sims)
        else:
            order = np.argpartition(-sims, n_take)[:n_take]
            order = order[np.argsort(-sims[order])]
        # De-dup while preserving order; return exactly kappa cells
        seen = set()
        cells = []
        for idx in order:
            c = int(idx)
            if c not in seen:
                seen.add(c)
                cells.append(c)
            if len(cells) == self.kappa:
                break
        # Pad if needed (edge case: M < kappa after de-dup)
        if len(cells) < self.kappa:
            for extra in range(self.M):
                if extra not in seen:
                    seen.add(extra)
                    cells.append(extra)
                if len(cells) == self.kappa:
                    break
        return cells

    def _cells_for_hybrid(self, keyid: str, key_vec: np.ndarray) -> list:
        """Hybrid: ceil(kappa/2) from hash(keyid) + floor(kappa/2) from embedding top-k.

        Dedup; pad with next-best embedding anchors to reach exactly kappa cells.
        """
        import math
        n_hash = math.ceil(self.kappa / 2)
        n_emb = math.floor(self.kappa / 2)

        hash_cells = _cells_for_key(keyid, n_hash, self.M)

        # Get embedding top cells (more than needed to allow dedup + pad)
        self._ensure_anchors()
        sims = self._A @ key_vec          # (M,)
        n_take = min(self.M, self.kappa + self.n_probe + n_hash)
        if n_take >= self.M:
            order = np.argsort(-sims)
        else:
            order = np.argpartition(-sims, n_take)[:n_take]
            order = order[np.argsort(-sims[order])]
        emb_order = [int(i) for i in order]

        seen = set(hash_cells[:n_hash])
        cells = list(hash_cells[:n_hash])

        # Add up to n_emb unique embedding cells
        for c in emb_order:
            if c not in seen:
                seen.add(c)
                cells.append(c)
            if len(cells) - n_hash >= n_emb:
                break

        # Pad if still short (should only trigger at very small M)
        for c in emb_order:
            if len(cells) >= self.kappa:
                break
            if c not in seen:
                seen.add(c)
                cells.append(c)
        for extra in range(self.M):
            if len(cells) >= self.kappa:
                break
            if extra not in seen:
                seen.add(extra)
                cells.append(extra)

        return cells[:self.kappa]

    # ------------------------------------------------------------------
    # PM-CRISP: Perona-Malik anisotropic diffusion key canonicalization
    # ------------------------------------------------------------------

    def _pm_build_canonical(self):
        """Build canonical key embeddings for all stored keys via PM diffusion.

        Algorithm (true PM: conductance recomputed each step):
        1. Build a k-NN graph (cosine distance) over stored key vectors.
           Conductance w_ij = exp(-(d_ij/K)^2), d_ij = cosine distance = 1 - cos(k_i, k_j).
           Edges only among the pm_neighbors nearest neighbors (conductance ~ 0 across
           large gaps between distinct entity clusters — the edge-preserving property).
        2. Iterative diffusion: for t in range(pm_iters):
               k_i <- normalize(k_i + pm_lambda * sum_j w_ij (k_j - k_i))
           Recompute w_ij from current positions each step.
        3. Result: per-key canonical embedding. Variants of one entity converge to
           a shared cluster mode; distinct clusters separated by a conductance gap
           stay apart (edge preservation).

        Budget note: the k-NN graph and conductance are derived from stored keys at
        query/build time and are NOT stored in the bank C. mem_bytes() reports only
        the bank C, consistent with EA. The PM graph is an O(N^2) scratch computation
        performed once per write batch.

        Limitation (prototype): canonicalization is batch — all stored keys are
        diffused together after the write, rather than fully online. A key written
        when the graph has few neighbors may get a suboptimal canonical position
        until the graph grows.
        """
        N = len(self._facts)
        if N == 0:
            self._pm_canonical_valid = True
            return

        # Collect all stored key vectors: shape (N, d)
        K = np.array([f[1] for f in self._facts], dtype=np.float64)
        # Already unit-norm (normalized on write), but re-normalize for safety
        K = _normalize_rows(K)

        k_neighbors = min(self.pm_neighbors, N - 1)

        if N == 1:
            # Single key: no diffusion possible
            self._pm_canonical = {self._facts[0][0]: K[0].copy()}
            self._pm_canonical_valid = True
            return

        # Compute pairwise cosine similarities: (N, N)
        sim_matrix = K @ K.T  # cosine since K is unit-norm
        # Clip to [-1, 1] for numerical safety
        sim_matrix = np.clip(sim_matrix, -1.0, 1.0)
        # Cosine distance d_ij = 1 - cos(k_i, k_j)
        dist_matrix = 1.0 - sim_matrix

        # Build k-NN index: for each row, indices of k_neighbors nearest (excluding self)
        # Use argpartition for efficiency
        knn_idx = np.zeros((N, k_neighbors), dtype=np.int32)
        for i in range(N):
            # Exclude self (distance 0)
            dists_i = dist_matrix[i].copy()
            dists_i[i] = np.inf
            if k_neighbors < N - 1:
                nn = np.argpartition(dists_i, k_neighbors)[:k_neighbors]
            else:
                nn = np.argsort(dists_i)[:k_neighbors]
            knn_idx[i] = nn

        # Determine conductance scale K: median of kNN distances
        if self.pm_K is not None:
            cond_K = float(self.pm_K)
        else:
            knn_dists = dist_matrix[np.arange(N)[:, None], knn_idx]  # (N, k_neighbors)
            cond_K = float(np.median(knn_dists))
            if cond_K < 1e-8:
                cond_K = 1e-8  # guard: all keys identical -> no meaningful diffusion

        # Diffuse: run pm_iters steps of anisotropic diffusion
        K_curr = K.copy()
        for _ in range(self.pm_iters):
            # Recompute cosine similarity from current positions
            K_curr_n = _normalize_rows(K_curr)
            sim_curr = K_curr_n @ K_curr_n.T
            sim_curr = np.clip(sim_curr, -1.0, 1.0)
            dist_curr = 1.0 - sim_curr

            K_new = K_curr.copy()
            for i in range(N):
                nbrs = knn_idx[i]
                d_ij = dist_curr[i, nbrs]           # (k_neighbors,)
                w_ij = np.exp(-(d_ij / cond_K) ** 2)  # (k_neighbors,)
                # Weighted influence: sum_j w_ij * (k_j - k_i)
                diff = K_curr[nbrs] - K_curr[i]     # (k_neighbors, d)
                delta = (w_ij[:, None] * diff).sum(axis=0)  # (d,)
                K_new[i] = K_curr[i] + self.pm_lambda * delta

            K_curr = _normalize_rows(K_new)

        # Store canonical vectors
        self._pm_canonical = {}
        for i, fact in enumerate(self._facts):
            self._pm_canonical[fact[0]] = K_curr[i].copy()
        self._pm_canonical_valid = True

    def _pm_diffuse_query(self, query_vec: np.ndarray) -> np.ndarray:
        """Diffuse a query vector toward the stored-key graph.

        For a query key that may be a typo or noisy variant (not in the key
        directory), we run a few PM diffusion steps pulling the query toward its
        nearest stored-key neighbors. This maps the noisy query to the same
        canonical cluster mode as the stored keys of that entity.

        Steps used: pm_iters (same as write diffusion).
        """
        if not self._pm_canonical_valid:
            self._pm_build_canonical()

        N = len(self._facts)
        if N == 0:
            return query_vec.copy()

        # Collect canonical stored key vectors (post-diffusion)
        K_canon = np.array(
            [self._pm_canonical[f[0]] for f in self._facts], dtype=np.float64
        )  # (N, d), already unit-norm from _pm_build_canonical

        k_neighbors = min(self.pm_neighbors, N)
        q = _normalize(query_vec)

        # Determine conductance scale from stored graph distances
        # Use same K as build-time: recompute from canonical positions
        sim_qK = K_canon @ q   # (N,) cosine similarities to stored canonicals
        sim_qK = np.clip(sim_qK, -1.0, 1.0)
        dist_qK = 1.0 - sim_qK  # cosine distances from query to each canonical

        # kNN of query in the stored canonical space
        if k_neighbors < N:
            nn_idx = np.argpartition(dist_qK, k_neighbors)[:k_neighbors]
        else:
            nn_idx = np.arange(N)

        if self.pm_K is not None:
            cond_K = float(self.pm_K)
        else:
            cond_K = float(np.median(dist_qK[nn_idx]))
            if cond_K < 1e-8:
                cond_K = 1e-8

        # Diffuse query toward the stored-key graph
        q_curr = q.copy()
        for _ in range(self.pm_iters):
            q_curr_n = _normalize(q_curr)
            sims_i = K_canon[nn_idx] @ q_curr_n   # (k_neighbors,)
            sims_i = np.clip(sims_i, -1.0, 1.0)
            d_ij = 1.0 - sims_i
            w_ij = np.exp(-(d_ij / cond_K) ** 2)
            diff = K_canon[nn_idx] - q_curr_n
            delta = (w_ij[:, None] * diff).sum(axis=0)
            q_curr = _normalize(q_curr_n + self.pm_lambda * delta)

        return q_curr

    def _select_cells(self, keyid: str, key_vec: np.ndarray) -> list:
        """Dispatch cell selection based on self.addressing."""
        if self.addressing == "hash":
            return _cells_for_key(keyid, self.kappa, self.M)
        elif self.addressing == "embedding":
            return self._cells_for_vec(key_vec)
        elif self.addressing == "hybrid":
            return self._cells_for_hybrid(keyid, key_vec)
        elif self.addressing == "pm":
            # PM write-side cell selection uses the raw key_vec (EA-style, stable).
            # PM diffusion is applied only at query time (in retrieve_1shot).
            return self._cells_for_vec(key_vec)
        else:
            raise ValueError(f"Unknown addressing mode: {self.addressing!r}")

    def _build_cache(self):
        """Precompute FFT keys and cell matrices for all facts.

        PM mode: cell matrix uses canonical (diffused) key vectors so that AMP
        decode_amp uses the same cells as those selected at write time.
        """
        N = len(self._facts)
        if N == 0:
            self._cache_valid = True
            return
        K = np.array([f[1] for f in self._facts], dtype=np.float64)  # (N, d)
        FK = rfft(K, axis=1)
        self._FK_inv_cache = np.conj(FK) / (np.abs(FK) + 1e-30)
        self._FK_norm_cache = FK / (np.abs(FK) + 1e-30)
        # Cell matrix: (N, kappa) — uses stored key vector (f[1]), not keyid hash,
        # when addressing != "hash".  This is the whole point of embedding addressing:
        # the cell selection is based on the key embedding, so noisy query vectors
        # that share char-grams with the canonical key land in overlapping cells.
        # PM mode: ensure canonical keys are built before selecting cells.
        if self.addressing == "pm" and not self._pm_canonical_valid:
            self._pm_build_canonical()
        self._cell_matrix_cache = np.array(
            [self._select_cells(f[0], f[1]) for f in self._facts],
            dtype=np.int32,
        )
        self._cache_valid = True

    # ------------------------------------------------------------------
    # Memory operations
    # ------------------------------------------------------------------

    def write(self, keyid: str, key_vec: np.ndarray, value_vec: np.ndarray, w: float = 1.0):
        """Add a binding to the cells, replacing only the directory entry.

        Repeated writes accumulate in memory. Use update() to subtract the
        estimated previous binding before inserting the new one.

        PM mode: cells are selected using the RAW (un-diffused) key embedding
        (same as CRISP-EA).  This keeps write-time cells stable — they do not
        change as more facts are added.  PM diffusion is applied ONLY at query
        time (see retrieve_1shot), where the noisy query vector is pulled toward
        the stored-key graph before cell lookup.

        Batch canonicalization note: the PM canonical-key graph is rebuilt lazily
        at query time over ALL stored keys (not per-write). This means the graph
        reflects the full set of stored keys at query time, which is more
        informative than a per-write partial graph.  The limitation (documented
        in _pm_build_canonical) is that PM is not fully streaming — one rebuild
        per query batch suffices for the prototype use-case.
        """
        key_vec = _normalize(key_vec)
        value_vec = _normalize(value_vec)
        # PM mode uses raw key_vec for cell selection (same as embedding mode)
        # so cells are stable across writes.
        cells = self._cells_for_vec(key_vec) if self.addressing == "pm" else self._select_cells(keyid, key_vec)
        bv = _bind(key_vec, value_vec, self.d)
        for m in cells:
            self.C[m] += w * bv
        if keyid not in self._key_dir:
            idx = len(self._facts)
            self._facts.append([keyid, key_vec, value_vec, w])
            self._key_dir[keyid] = idx
        else:
            idx = self._key_dir[keyid]
            self._facts[idx] = [keyid, key_vec, value_vec, w]
        self._invalidate_cache()

    def update(self, keyid: str, key_vec: np.ndarray, value_vec_new: np.ndarray, w: float = 1.0):
        """Destructive update: subtract old estimate, add new binding.

        PM mode: uses raw key_vec for cell selection (same stable cells as write).
        """
        key_vec = _normalize(key_vec)
        value_vec_new = _normalize(value_vec_new)
        # PM mode uses raw key_vec for cell selection (stable, consistent with write)
        cells = self._cells_for_vec(key_vec) if self.addressing == "pm" else self._select_cells(keyid, key_vec)

        if self.destructive_update and keyid in self._key_dir:
            v_old = self.retrieve_1shot(key_vec, keyid)
            old_bv = _bind(key_vec, v_old, self.d)
            new_bv = _bind(key_vec, value_vec_new, self.d)
            for m in cells:
                self.C[m] += new_bv - old_bv
        else:
            bv = _bind(key_vec, value_vec_new, self.d)
            for m in cells:
                self.C[m] += w * bv

        if keyid in self._key_dir:
            idx = self._key_dir[keyid]
            self._facts[idx] = [keyid, key_vec, value_vec_new, w]
        else:
            idx = len(self._facts)
            self._facts.append([keyid, key_vec, value_vec_new, w])
            self._key_dir[keyid] = idx

        self._invalidate_cache()

    def decay(self):
        """Global decay: C *= (1 - lam)."""
        if self.lam > 0:
            self.C *= (1.0 - self.lam)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve_1shot(self, query_key: np.ndarray, keyid: str | None = None) -> np.ndarray:
        """1-shot retrieval: mean unbind across kappa cells.

        In embedding/hybrid mode, cells are selected from the QUERY key vector
        (not the keyid string).  A noisy query that shares char-grams with the
        canonical key will have a similar embedding and hit overlapping cells —
        which is the core robustness mechanism of CRISP-EA.

        In PM mode, the query key is diffused toward the stored-key graph before
        cell selection (pulling a typo/noisy query toward its entity's canonical
        cluster mode). The ORIGINAL (un-diffused) key is used for unbinding, since
        the bank was written with the original stored key.
        """
        query_key = _normalize(query_key)

        if self.addressing == "hash":
            # v1 path: use keyid string for hashing (exact v1 behavior)
            if keyid is not None:
                cells = _cells_for_key(keyid, self.kappa, self.M)
            else:
                kid = str(query_key.tobytes()[:16])
                cells = _cells_for_key(kid, self.kappa, self.M)
            unbind_key = query_key

        elif self.addressing == "pm":
            # PM path:
            # - If the query keyid is known (exact stored key), use the raw stored
            #   key_vec for cells — same cells as were used at write time (stable).
            # - If the query is noisy/unknown (typo, paraphrase), diffuse it toward
            #   the stored-key graph and use the diffused vec for cell lookup.
            #   This pulls a typo query toward the entity's canonical cluster mode,
            #   so it lands in the same cells as the stored canonical key.
            if keyid is not None and keyid in self._key_dir:
                # Known key: use the stored raw key_vec (same cells as write)
                stored_key = self._facts[self._key_dir[keyid]][1]
                cells = self._cells_for_vec(stored_key)
                unbind_key = stored_key
            else:
                # Unknown / noisy query: diffuse toward stored-key graph
                if not self._pm_canonical_valid:
                    self._pm_build_canonical()
                diffused = self._pm_diffuse_query(query_key)
                cells = self._cells_for_vec(diffused)
                unbind_key = query_key

        else:
            # embedding / hybrid: use the query vector (robust to key-string noise)
            if keyid is not None:
                cells = self._select_cells(keyid, query_key)
            else:
                cells = self._cells_for_vec(query_key)
            unbind_key = query_key

        acc = np.zeros(self.d, dtype=np.float64)
        for m in cells:
            acc += _unbind(unbind_key, self.C[m], self.d)
        acc /= self.kappa
        return _normalize(acc)

    def decode_amp(self) -> list:
        """
        Fully-vectorized iterative interference cancellation.

        Revision (H2 stability fix): Onsager correction (per-fact self-
        subtraction) + EMA damping (alpha=0.5) prevent divergence at rho > 1.
        Warm-started from 1-shot estimates.  All inner loops replaced with
        NumPy advanced indexing for O(T * kappa * d * log d) throughput.
        """
        N = len(self._facts)
        if N == 0:
            return []

        if not self._cache_valid:
            self._build_cache()

        cell_mat = self._cell_matrix_cache   # (N, kappa) int32
        FK_inv = self._FK_inv_cache          # (N, Fhalf) complex
        FK_norm = self._FK_norm_cache        # (N, Fhalf) complex
        weights = np.array([f[3] for f in self._facts], dtype=np.float64)  # (N,)
        d = self.d
        kappa = self.kappa
        Fhalf = d // 2 + 1

        # 1-shot warm start (fully vectorized)
        C_gathered = self.C[cell_mat]              # (N, kappa, d)
        C_mean = C_gathered.mean(axis=1)           # (N, d)
        vhat = irfft(FK_inv * rfft(C_mean, axis=1), n=d, axis=1)  # (N, d)
        vhat = _normalize_rows(vhat)

        alpha = 0.5  # EMA damping

        for t in range(self.T):
            # 1. Bind all estimates: bound (N, d)
            FV_hat = rfft(vhat, axis=1)            # (N, Fhalf)
            bound = irfft(FK_norm * FV_hat, n=d, axis=1)  # (N, d)

            # 2. Scatter-add to build Chat (M, d)
            # Repeat each bound vector kappa times for scatter
            # bound_rep[i*kappa + j] = weights[i] * bound[i]
            w_bound = weights[:, None] * bound     # (N, d), weighted
            w_bound_rep = np.repeat(w_bound, kappa, axis=0)  # (N*kappa, d)
            Chat = np.zeros((self.M, d), dtype=np.float64)
            np.add.at(Chat, cell_mat.ravel(), w_bound_rep)

            # 3. Global residual R = C - Chat  (M, d)
            R = self.C - Chat

            # 4. Onsager correction: for each fact i, add back its self-contribution
            # R_onsager[i, j, :] = R[cell_mat[i,j]] + weights[i] * bound[i]
            R_gathered = R[cell_mat]               # (N, kappa, d)
            self_contrib = (weights[:, None, None] * bound[:, None, :])  # (N, 1, d)
            R_onsager = R_gathered + self_contrib  # (N, kappa, d)

            # 5. Mean across kappa cells, then unbind
            R_mean = R_onsager.mean(axis=1)        # (N, d)
            FR_mean = rfft(R_mean, axis=1)         # (N, Fhalf)
            delta = irfft(FK_inv * FR_mean, n=d, axis=1)  # (N, d)

            if self.discrete_codebook and self.value_codebook is not None:
                # Snap each estimate to nearest codebook atom
                cands = _normalize_rows(vhat + delta)  # (N, d)
                # Batch cosine: (N, K_atoms)
                sims = cands @ self.value_codebook.T
                best = np.argmax(sims, axis=1)     # (N,)
                new_vhat = self.value_codebook[best]
            else:
                new_vhat = _normalize_rows(delta)

            # 6. EMA damping
            blended = alpha * new_vhat + (1.0 - alpha) * vhat
            vhat = _normalize_rows(blended)

        return [(self._facts[i][0], vhat[i]) for i in range(N)]

    def query(self, query_key: np.ndarray, keyid: str | None = None) -> np.ndarray:
        """Cached AMP uses the supplied known ID and ignores query_key.
        The one-shot fallback uses the query vector.
        """
        if (
            self.use_cancellation
            and self.T > 0
            and keyid is not None
            and keyid in self._key_dir
        ):
            # Run decode_amp once and cache results for all subsequent queries
            if not self._amp_cache_valid:
                self._amp_cache = self.decode_amp()
                self._amp_cache_valid = True
            idx = self._key_dir.get(keyid)
            if idx is not None and self._amp_cache and idx < len(self._amp_cache):
                return _normalize(self._amp_cache[idx][1])
        return self.retrieve_1shot(query_key, keyid)

    def mem_bytes(self) -> int:
        """Bank bytes only. Excludes the fact directory, vectors and caches."""
        return self.C.nbytes

    def __len__(self) -> int:
        return len(self._facts)
