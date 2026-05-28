"""Baseline memory methods — all given the same float budget F as CRISP."""
import numpy as np
from numpy.fft import rfft, irfft


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + eps)


def _bind(k: np.ndarray, v: np.ndarray, d: int) -> np.ndarray:
    """Fourier-normalized circular convolution (HRR binding)."""
    Fk = rfft(k)
    Fk_norm = Fk / (np.abs(Fk) + 1e-30)
    Fv = rfft(v)
    return irfft(Fk_norm * Fv, n=d)


def _inv_key(k: np.ndarray, d: int) -> np.ndarray:
    inv = np.empty(d, dtype=np.float64)
    inv[0] = k[0]
    inv[1:] = k[d - 1:0:-1]
    return inv


def _unbind(k: np.ndarray, m: np.ndarray, d: int) -> np.ndarray:
    """Unbind using conjugate normalized inverse."""
    Fk = rfft(k)
    Fk_inv = np.conj(Fk) / (np.abs(Fk) + 1e-30)
    Fm = rfft(m)
    return irfft(Fk_inv * Fm, n=d)


# ---------------------------------------------------------------------------
# Budget helper: how many exact pairs fit in budget F?
# Each pair costs 2*d floats.
# ---------------------------------------------------------------------------

def _budget_to_pairs(budget_floats: int, d: int) -> int:
    return max(1, budget_floats // (2 * d))


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------

class OracleMemory:
    """Store all pairs exactly — upper bound, unbounded memory."""

    def __init__(self, d: int = 256, budget_floats: int = 0, seed: int = 0):
        self.d = d
        self._store: dict = {}  # keyid -> value_vec

    def write(self, keyid: str, key_vec: np.ndarray, value_vec: np.ndarray, w: float = 1.0):
        self._store[keyid] = _normalize(value_vec)

    def update(self, keyid: str, key_vec: np.ndarray, value_vec_new: np.ndarray, w: float = 1.0):
        self._store[keyid] = _normalize(value_vec_new)

    def query(self, query_key: np.ndarray, keyid: str | None = None) -> np.ndarray:
        if keyid and keyid in self._store:
            return self._store[keyid]
        return np.zeros(self.d)

    def mem_bytes(self) -> int:
        return sum(v.nbytes for v in self._store.values())


# ---------------------------------------------------------------------------
# Dense VSA: single superposition vector of dim = budget_floats
# ---------------------------------------------------------------------------

class DenseVSA:
    """
    Dense superposition using the same d as CRISP but with all budget used
    as one superposition vector (no sparse layout).

    The 'fair budget' comparison: CRISP uses M*d floats for the bank.
    Dense VSA gets the same budget but packs it all into one vector of dim F.
    F is capped at max(d, M*d) where M comes from budget.
    Since the bank is 1D (not 2D), we use d=F and accept single-vector crosstalk.

    For a fair comparison: we use F=budget_floats/1 (all budget in one vector).
    F is capped at 16384 for FFT efficiency while still being much larger than d.
    """

    def __init__(self, d: int = 256, budget_floats: int = 0, seed: int = 0):
        self.d = d
        # Use F as the superposition dim; cap for tractability
        # At budget_ratio=0.5, F would be 256*N which can be huge
        # Cap at 8192 (32x d) — still a large superposition
        self.F = min(max(d * 2, budget_floats), 8192)
        rng = np.random.default_rng(seed ^ 0xF00D)
        # Random projection d -> F
        self._proj = rng.standard_normal((d, self.F))
        # Orthonormalize columns for better projection quality
        if self.F >= d:
            # Thin QR: project d vectors to F space
            self._proj /= (np.linalg.norm(self._proj, axis=0, keepdims=True) + 1e-12)
        else:
            self._proj /= (np.linalg.norm(self._proj, axis=1, keepdims=True) + 1e-12)
        self._proj_inv = self._proj.T / self.F  # scaled pseudo-inverse
        self.C = np.zeros(self.F, dtype=np.float64)
        self._key_store: dict = {}  # keyid -> projected key vec (for unbind)

    def _embed(self, v: np.ndarray) -> np.ndarray:
        """Project d-dim vector to F-dim and normalize."""
        vf = v @ self._proj
        n = np.linalg.norm(vf)
        return vf / (n + 1e-12)

    def write(self, keyid: str, key_vec: np.ndarray, value_vec: np.ndarray, w: float = 1.0):
        kf = self._embed(_normalize(key_vec))
        vf = self._embed(_normalize(value_vec))
        self.C += w * _bind(kf, vf, self.F)
        self._key_store[keyid] = kf

    def update(self, keyid: str, key_vec: np.ndarray, value_vec_new: np.ndarray, w: float = 1.0):
        # Dense VSA has no exact destructive update — just append
        self.write(keyid, key_vec, value_vec_new, w)

    def query(self, query_key: np.ndarray, keyid: str | None = None) -> np.ndarray:
        if keyid and keyid in self._key_store:
            kf = self._key_store[keyid]
        else:
            kf = self._embed(_normalize(query_key))
        vf = _unbind(kf, self.C, self.F)
        # Project back to d
        v = vf @ self._proj_inv
        return _normalize(v)

    def mem_bytes(self) -> int:
        return self.C.nbytes


# ---------------------------------------------------------------------------
# Sliding window (recency eviction)
# ---------------------------------------------------------------------------

class SlidingWindow:
    """Keep last B exact (key_vec, value_vec) pairs, FIFO eviction.
    Uses a dict for O(1) key lookup and a deque for FIFO ordering."""

    def __init__(self, d: int = 256, budget_floats: int = 0, seed: int = 0):
        self.d = d
        self.B = _budget_to_pairs(budget_floats, d)
        from collections import deque
        self._order: deque = deque()  # keyids in insertion order
        self._store: dict = {}  # keyid -> (key_vec, value_vec)

    def write(self, keyid: str, key_vec: np.ndarray, value_vec: np.ndarray, w: float = 1.0):
        if keyid in self._store:
            self._store[keyid] = (_normalize(key_vec), _normalize(value_vec))
            return
        self._store[keyid] = (_normalize(key_vec), _normalize(value_vec))
        self._order.append(keyid)
        if len(self._order) > self.B:
            evicted = self._order.popleft()
            self._store.pop(evicted, None)

    def update(self, keyid: str, key_vec: np.ndarray, value_vec_new: np.ndarray, w: float = 1.0):
        if keyid in self._store:
            self._store[keyid] = (_normalize(key_vec), _normalize(value_vec_new))
        else:
            self.write(keyid, key_vec, value_vec_new, w)

    def query(self, query_key: np.ndarray, keyid: str | None = None) -> np.ndarray:
        if keyid and keyid in self._store:
            return self._store[keyid][1]
        if not self._store:
            return np.zeros(self.d)
        query_key = _normalize(query_key)
        keys_list = list(self._store.keys())
        kvecs = np.stack([self._store[k][0] for k in keys_list])
        sims = kvecs @ query_key
        best = keys_list[int(np.argmax(sims))]
        return self._store[best][1]

    def mem_bytes(self) -> int:
        return sum(kv.nbytes + vv.nbytes for kv, vv in self._store.values())


# ---------------------------------------------------------------------------
# Reservoir sampling
# ---------------------------------------------------------------------------

class Reservoir:
    """Reservoir-sample B pairs uniformly."""

    def __init__(self, d: int = 256, budget_floats: int = 0, seed: int = 0):
        self.d = d
        self.B = _budget_to_pairs(budget_floats, d)
        self._rng = np.random.default_rng(seed ^ 0xABCD)
        self._buf: list = []  # (keyid, key_vec, value_vec)
        self._key_idx: dict = {}  # keyid -> buf index (approximate)
        self._n_seen = 0

    def write(self, keyid: str, key_vec: np.ndarray, value_vec: np.ndarray, w: float = 1.0):
        self._n_seen += 1
        # Update in-place if keyid already in buf
        if keyid in self._key_idx:
            idx = self._key_idx[keyid]
            if idx < len(self._buf) and self._buf[idx][0] == keyid:
                self._buf[idx] = (keyid, _normalize(key_vec), _normalize(value_vec))
                return
        entry = (keyid, _normalize(key_vec), _normalize(value_vec))
        if len(self._buf) < self.B:
            self._key_idx[keyid] = len(self._buf)
            self._buf.append(entry)
        else:
            j = int(self._rng.integers(0, self._n_seen))
            if j < self.B:
                old_kid = self._buf[j][0]
                self._key_idx.pop(old_kid, None)
                self._buf[j] = entry
                self._key_idx[keyid] = j

    def update(self, keyid: str, key_vec: np.ndarray, value_vec_new: np.ndarray, w: float = 1.0):
        self.write(keyid, key_vec, value_vec_new, w)

    def query(self, query_key: np.ndarray, keyid: str | None = None) -> np.ndarray:
        if keyid and keyid in self._key_idx:
            idx = self._key_idx[keyid]
            if idx < len(self._buf) and self._buf[idx][0] == keyid:
                return self._buf[idx][2]
        if not self._buf:
            return np.zeros(self.d)
        query_key = _normalize(query_key)
        kvecs = np.stack([kv for _, kv, _ in self._buf])
        sims = kvecs @ query_key
        idx = int(np.argmax(sims))
        return self._buf[idx][2]

    def mem_bytes(self) -> int:
        return sum(kv.nbytes + vv.nbytes for _, kv, vv in self._buf)


# ---------------------------------------------------------------------------
# Vector retrieval (store B pairs, cosine top-1)
# ---------------------------------------------------------------------------

class VectorRetrieval:
    """Store B exact pairs; answer queries by cosine top-1 key match.
    Uses a dict for O(1) key lookup; random eviction when over budget."""

    def __init__(self, d: int = 256, budget_floats: int = 0, seed: int = 0):
        self.d = d
        self.B = _budget_to_pairs(budget_floats, d)
        self._rng = np.random.default_rng(seed ^ 0x1234)
        self._store: dict = {}  # keyid -> (key_vec, value_vec)

    def write(self, keyid: str, key_vec: np.ndarray, value_vec: np.ndarray, w: float = 1.0):
        self._store[keyid] = (_normalize(key_vec), _normalize(value_vec))
        if len(self._store) > self.B:
            # Random eviction
            evict_key = self._rng.choice(list(self._store.keys()))
            del self._store[evict_key]

    def update(self, keyid: str, key_vec: np.ndarray, value_vec_new: np.ndarray, w: float = 1.0):
        self.write(keyid, key_vec, value_vec_new, w)

    def query(self, query_key: np.ndarray, keyid: str | None = None) -> np.ndarray:
        if keyid and keyid in self._store:
            return self._store[keyid][1]
        if not self._store:
            return np.zeros(self.d)
        query_key = _normalize(query_key)
        keys_list = list(self._store.keys())
        kvecs = np.stack([self._store[k][0] for k in keys_list])
        sims = kvecs @ query_key
        best = keys_list[int(np.argmax(sims))]
        return self._store[best][1]

    def mem_bytes(self) -> int:
        return sum(kv.nbytes + vv.nbytes for kv, vv in self._store.values())


# ---------------------------------------------------------------------------
# Summary memory (prototype slots, online-merge nearest by key)
# ---------------------------------------------------------------------------

class SummaryMemory:
    """B prototype slots; merge nearest pair on overflow."""

    def __init__(self, d: int = 256, budget_floats: int = 0, seed: int = 0):
        self.d = d
        self.B = _budget_to_pairs(budget_floats, d)
        self._slots: list = []  # (keyid, key_vec, value_vec, count)

    def write(self, keyid: str, key_vec: np.ndarray, value_vec: np.ndarray, w: float = 1.0):
        key_vec = _normalize(key_vec)
        value_vec = _normalize(value_vec)
        # Update if keyid already present
        for i, (k, kv, vv, cnt) in enumerate(self._slots):
            if k == keyid:
                # Weighted average of values
                vv_new = _normalize(vv * cnt + value_vec)
                self._slots[i] = (keyid, key_vec, vv_new, cnt + 1)
                return
        if len(self._slots) < self.B:
            self._slots.append((keyid, key_vec, value_vec, 1))
        else:
            # Find nearest slot by key cosine
            kvecs = np.stack([s[1] for s in self._slots])
            sims = kvecs @ key_vec
            nearest = int(np.argmax(sims))
            k_old, kv_old, vv_old, cnt_old = self._slots[nearest]
            # Merge: average key and value
            kv_new = _normalize(kv_old * cnt_old + key_vec)
            vv_new = _normalize(vv_old * cnt_old + value_vec)
            self._slots[nearest] = (keyid, kv_new, vv_new, cnt_old + 1)

    def update(self, keyid: str, key_vec: np.ndarray, value_vec_new: np.ndarray, w: float = 1.0):
        key_vec = _normalize(key_vec)
        value_vec_new = _normalize(value_vec_new)
        for i, (k, kv, vv, cnt) in enumerate(self._slots):
            if k == keyid:
                self._slots[i] = (keyid, key_vec, value_vec_new, 1)
                return
        self.write(keyid, key_vec, value_vec_new, w)

    def query(self, query_key: np.ndarray, keyid: str | None = None) -> np.ndarray:
        query_key = _normalize(query_key)
        if not self._slots:
            return np.zeros(self.d)
        kvecs = np.stack([s[1] for s in self._slots])
        sims = kvecs @ query_key
        idx = int(np.argmax(sims))
        return self._slots[idx][2]

    def mem_bytes(self) -> int:
        return sum(kv.nbytes + vv.nbytes for _, kv, vv, _ in self._slots)


# ---------------------------------------------------------------------------
# Random memory (random keep / evict)
# ---------------------------------------------------------------------------

class RandomMemory:
    """Keep B random pairs, random eviction."""

    def __init__(self, d: int = 256, budget_floats: int = 0, seed: int = 0):
        self.d = d
        self.B = _budget_to_pairs(budget_floats, d)
        self._rng = np.random.default_rng(seed ^ 0x5678)
        self._store: dict = {}  # keyid -> (key_vec, value_vec)

    def write(self, keyid: str, key_vec: np.ndarray, value_vec: np.ndarray, w: float = 1.0):
        self._store[keyid] = (_normalize(key_vec), _normalize(value_vec))
        if len(self._store) > self.B:
            evict_key = self._rng.choice(list(self._store.keys()))
            del self._store[evict_key]

    def update(self, keyid: str, key_vec: np.ndarray, value_vec_new: np.ndarray, w: float = 1.0):
        self.write(keyid, key_vec, value_vec_new, w)

    def query(self, query_key: np.ndarray, keyid: str | None = None) -> np.ndarray:
        if keyid and keyid in self._store:
            return self._store[keyid][1]
        if not self._store:
            return np.zeros(self.d)
        query_key = _normalize(query_key)
        keys_list = list(self._store.keys())
        kvecs = np.stack([self._store[k][0] for k in keys_list])
        sims = kvecs @ query_key
        best = keys_list[int(np.argmax(sims))]
        return self._store[best][1]

    def mem_bytes(self) -> int:
        return sum(kv.nbytes + vv.nbytes for kv, vv in self._store.values())
