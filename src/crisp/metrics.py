"""Metrics for CRISP experiments."""
import numpy as np
import time
from typing import Callable, List, Tuple, Optional, Dict


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + eps)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_normalize(a), _normalize(b)))


def recall_at_1(
    predicted: np.ndarray,
    true_value: np.ndarray,
    candidate_set: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> float:
    """
    Recall@1: 1 if predicted is closer to true_value than any other candidate.
    If no candidate set given, uses cosine threshold.
    """
    pred = _normalize(predicted)
    gold = _normalize(true_value)
    cos_gold = float(np.dot(pred, gold))

    if candidate_set is not None and len(candidate_set) > 1:
        sims = candidate_set @ pred  # (C,)
        best_idx = int(np.argmax(sims))
        # Check if true_value is at best_idx
        gold_sims = candidate_set @ gold
        gold_idx = int(np.argmax(gold_sims))
        return float(best_idx == gold_idx)
    else:
        return float(cos_gold >= threshold)


def mean_cosine(predicted: np.ndarray, true_value: np.ndarray) -> float:
    return _cosine(predicted, true_value)


def update_accuracy(
    predicted: np.ndarray,
    latest_value: np.ndarray,
    stale_values: Optional[List[np.ndarray]] = None,
    threshold: float = 0.5,
) -> float:
    """1 if prediction is closest to latest value (not stale)."""
    pred = _normalize(predicted)
    gold = _normalize(latest_value)
    cos_latest = float(np.dot(pred, gold))

    if stale_values:
        stale_cos = [float(np.dot(pred, _normalize(s))) for s in stale_values]
        max_stale = max(stale_cos) if stale_cos else -1.0
        return float(cos_latest >= threshold and cos_latest > max_stale)
    return float(cos_latest >= threshold)


def stale_suppression(
    predicted: np.ndarray,
    stale_values: Optional[List[np.ndarray]] = None,
) -> float:
    """1 - mean cosine to stale values.  Higher = better stale suppression."""
    if not stale_values:
        return 1.0
    pred = _normalize(predicted)
    stale_cos = [float(np.dot(pred, _normalize(s))) for s in stale_values]
    return 1.0 - float(np.mean(stale_cos))


def interference_rate(
    predicted: np.ndarray,
    true_value: np.ndarray,
    all_stored_values: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> float:
    """
    Fraction of errors attributable to crosstalk (retrieved a stored but wrong value).
    """
    pred = _normalize(predicted)
    gold = _normalize(true_value)
    if float(np.dot(pred, gold)) >= threshold:
        return 0.0  # correct — no interference

    if all_stored_values is not None and len(all_stored_values) > 0:
        sims = all_stored_values @ pred
        # Is the prediction close to any stored (but wrong) value?
        if float(np.max(sims)) >= threshold:
            return 1.0  # interference: retrieved wrong stored value
    return 0.0  # miss (not a stored value)


def false_positive_collision_rate(
    pred: np.ndarray,
    gold: np.ndarray,
    value_set: np.ndarray,
    gold_index: int,
) -> float:
    """
    Returns 1.0 if the nearest neighbor of pred in value_set is a DIFFERENT entity's
    value than gold (a false-positive collision), else 0.0.

    A collision means the memory returned something plausible but wrong — this is the
    key failure mode of embedding addressing when two distinct entities have similar
    key embeddings (their cells overlap, causing crosstalk).

    Parameters
    ----------
    pred : (d,) predicted value vector
    gold : (d,) true value vector for this query
    value_set : (V, d) matrix of all stored value vectors (one per entity)
    gold_index : int  index into value_set corresponding to gold (the correct entity)
    """
    if value_set is None or len(value_set) < 2:
        return 0.0
    pred_n = _normalize(pred)
    sims = value_set @ pred_n            # (V,)
    best_idx = int(np.argmax(sims))
    # Collision: nearest is a different entity's value
    return float(best_idx != gold_index)


# ---------------------------------------------------------------------------
# Full evaluation harness
# ---------------------------------------------------------------------------

def evaluate(
    memory_obj,
    task,
    seed: int = 0,
) -> dict:
    """
    Run a complete evaluation for a memory object on a TaskData.

    Returns a dict of all metrics.
    """
    d = task.d
    value_set = task.value_set

    cosines = []
    recalls = []
    update_accs = []
    stale_sups = []
    interferences = []

    query_times = []

    for keyid, q_vec in task.queries:
        t0 = time.perf_counter()
        pred = memory_obj.query(q_vec, keyid)
        query_times.append(time.perf_counter() - t0)

        if keyid not in task.gold:
            continue
        gold = task.gold[keyid]

        cos = mean_cosine(pred, gold)
        cosines.append(cos)

        r1 = recall_at_1(pred, gold, value_set)
        recalls.append(r1)

        stale_vals = task.stale_values.get(keyid, []) if task.stale_values else []
        ua = update_accuracy(pred, gold, stale_vals if stale_vals else None)
        update_accs.append(ua)

        ss = stale_suppression(pred, stale_vals if stale_vals else None)
        stale_sups.append(ss)

        if value_set is not None:
            intrf = interference_rate(pred, gold, value_set)
        else:
            intrf = interference_rate(pred, gold, None)
        interferences.append(intrf)

    n = len(cosines) if cosines else 1

    return {
        "recall_at_1": float(np.mean(recalls)) if recalls else 0.0,
        "mean_cosine": float(np.mean(cosines)) if cosines else 0.0,
        "update_accuracy": float(np.mean(update_accs)) if update_accs else 0.0,
        "stale_suppression": float(np.mean(stale_sups)) if stale_sups else 0.0,
        "interference_rate": float(np.mean(interferences)) if interferences else 0.0,
        "mean_query_time_s": float(np.mean(query_times)) if query_times else 0.0,
        "mem_bytes": memory_obj.mem_bytes() if hasattr(memory_obj, "mem_bytes") else 0,
        "n_queries": len(recalls),
    }


# ---------------------------------------------------------------------------
# VALUE DECODER — exact-text answer decoding via codebook nearest neighbour
# ---------------------------------------------------------------------------

class ValueCodebook:
    """
    Maintains a codebook of distinct value strings <-> value vectors.

    Decoding: recovered value vector -> nearest-neighbour in codebook ->
    value string (exact text answer).

    This is the crucial upgrade from vector identification to exact-answer
    reporting. The codebook is built from all distinct value strings seen
    during fact writing.
    """

    def __init__(self):
        self._strings: List[str] = []       # list of distinct value strings
        self._vecs: Optional[np.ndarray] = None  # (K, d) matrix, lazily stacked
        self._dirty: bool = True

    def add(self, value_string: str, value_vec: np.ndarray) -> int:
        """Add a value string and its vector to the codebook.

        Returns the index of the entry (existing or new).
        Duplicate strings are stored only once (latest vector wins).
        """
        try:
            idx = self._strings.index(value_string)
        except ValueError:
            idx = len(self._strings)
            self._strings.append(value_string)
        # Always update the vector (stores latest embedding of this string)
        # Rebuild matrix lazily
        if self._vecs is None:
            self._vecs = np.zeros((1, len(value_vec)), dtype=np.float64)
        else:
            if idx >= len(self._vecs):
                # Expand
                new_vecs = np.zeros((idx + 1, self._vecs.shape[1]), dtype=np.float64)
                new_vecs[:len(self._vecs)] = self._vecs
                self._vecs = new_vecs
        n = np.linalg.norm(value_vec)
        self._vecs[idx] = value_vec / (n + 1e-12)
        self._dirty = True
        return idx

    def _build(self):
        """Ensure internal matrix is consistent."""
        if self._dirty and self._vecs is not None:
            # Re-normalize all rows
            norms = np.linalg.norm(self._vecs, axis=1, keepdims=True)
            self._vecs = self._vecs / (norms + 1e-12)
            self._dirty = False

    def decode(self, pred_vec: np.ndarray) -> Tuple[int, str, float]:
        """
        Decode a predicted value vector to the nearest codebook entry.

        Returns
        -------
        (best_idx, best_string, cosine_similarity)
        """
        if not self._strings or self._vecs is None:
            return -1, "", 0.0
        self._build()
        pred_n = _normalize(pred_vec)
        sims = self._vecs @ pred_n   # (K,)
        # Dot products at machine precision may swap order across BLAS
        # thread counts. Break numerical ties by first insertion, without
        # using the expected answer or changing well-separated predictions.
        if not np.all(np.isfinite(sims)):
            raise ValueError("Non-finite codebook similarities")
        best_idx = int(np.flatnonzero(sims >= sims.max() - 1e-12)[0])
        return best_idx, self._strings[best_idx], float(sims[best_idx])

    def index_of(self, value_string: str) -> int:
        """Return the index of value_string in the codebook, or -1 if absent."""
        try:
            return self._strings.index(value_string)
        except ValueError:
            return -1

    def string_at(self, idx: int) -> str:
        if 0 <= idx < len(self._strings):
            return self._strings[idx]
        return ""

    def __len__(self) -> int:
        return len(self._strings)


def decode_value_metrics(
    pred_vec: np.ndarray,
    codebook: "ValueCodebook",
    gold_string: str,
    stale_string: Optional[str],
    all_gold_strings: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute value-decoding metrics for a single query.

    Parameters
    ----------
    pred_vec : (d,) predicted value vector from memory
    codebook : ValueCodebook with all stored value strings
    gold_string : correct answer string for this query
    stale_string : old (outdated) answer string, or None
    all_gold_strings : all distinct gold strings for OTHER entities
                       (used to compute wrong_entity_collision_rate)

    Returns
    -------
    dict with keys:
        cosine_fidelity       : cosine(pred, gold_vec)
        exact_answer_accuracy : 1 if decoded string == gold_string
        stale_answer_rate     : 1 if decoded string == stale_string
        wrong_entity_collision_rate : 1 if decoded string is another entity's value
    """
    best_idx, best_string, best_cos = codebook.decode(pred_vec)

    # Cosine fidelity to gold
    gold_idx = codebook.index_of(gold_string)
    if gold_idx >= 0 and codebook._vecs is not None and gold_idx < len(codebook._vecs):
        codebook._build()
        pred_n = _normalize(pred_vec)
        cosine_fidelity = float(np.dot(codebook._vecs[gold_idx], pred_n))
    else:
        cosine_fidelity = 0.0

    exact_answer_accuracy = float(best_string == gold_string)

    stale_answer_rate = 0.0
    if stale_string is not None and stale_string != "":
        stale_answer_rate = float(best_string == stale_string)

    wrong_entity_collision_rate = 0.0
    if all_gold_strings is not None:
        # Collision: decoded to a DIFFERENT entity's value (not gold, not stale)
        others = set(all_gold_strings) - {gold_string}
        if stale_string:
            others -= {stale_string}
        wrong_entity_collision_rate = float(best_string in others)

    return {
        "cosine_fidelity": cosine_fidelity,
        "exact_answer_accuracy": exact_answer_accuracy,
        "stale_answer_rate": stale_answer_rate,
        "wrong_entity_collision_rate": wrong_entity_collision_rate,
        "decoded_string": best_string,
        "decoded_cos": best_cos,
    }
