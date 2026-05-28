"""Task generators for the CRISP experiment suite."""
import numpy as np
import string
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# ---------------------------------------------------------------------------
# Text embedding (no torch, no model download)
# ---------------------------------------------------------------------------

def _make_embedder(d: int, seed: int):
    """
    Return a function embed(text) -> unit-norm R^d vector.

    Pipeline:
      - sklearn HashingVectorizer (char_wb, 3-5-grams, 4096 features)
      - Fixed seeded Gaussian random projection to d
      - L2 normalize
    """
    from sklearn.feature_extraction.text import HashingVectorizer
    vectorizer = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        n_features=4096,
        norm="l2",
        alternate_sign=False,
    )
    rng = np.random.default_rng(seed ^ 0xDEAD_BEEF)
    proj = rng.standard_normal((4096, d))
    # Normalize columns of projection matrix
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-12

    def embed(text: str) -> np.ndarray:
        sparse = vectorizer.transform([text])
        dense = np.asarray(sparse.todense(), dtype=np.float64)[0]
        v = dense @ proj
        n = np.linalg.norm(v)
        return v / (n + 1e-12)

    return embed


# ---------------------------------------------------------------------------
# Dataclass for a task
# ---------------------------------------------------------------------------

@dataclass
class TaskData:
    """Holds everything needed to run one experiment."""
    task_name: str
    # facts: list of (keyid, key_vec, value_vec, t_write_order)
    facts: List[Tuple[str, np.ndarray, np.ndarray, int]]
    # queries: list of (keyid, query_key_vec)
    queries: List[Tuple[str, np.ndarray]]
    # gold: dict keyid -> true value_vec (latest)
    gold: dict
    # stale_values: dict keyid -> list of old (stale) value_vecs (for update tasks)
    stale_values: dict = field(default_factory=dict)
    # value_set: optional set of candidate value vecs for recall@1
    value_set: Optional[np.ndarray] = None
    d: int = 256


# ---------------------------------------------------------------------------
# Random unit vector helper
# ---------------------------------------------------------------------------

def _rand_unit(rng: np.random.Generator, d: int, n: int = 1) -> np.ndarray:
    v = rng.standard_normal((n, d))
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v if n > 1 else v[0]


def _add_noise(v: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add Gaussian noise and re-normalize."""
    noisy = v + sigma * rng.standard_normal(v.shape)
    n = np.linalg.norm(noisy, axis=-1, keepdims=True)
    return noisy / (n + 1e-12)


# ---------------------------------------------------------------------------
# Task generators
# ---------------------------------------------------------------------------

def make_assoc_recall(N: int, d: int = 256, seed: int = 0) -> TaskData:
    """
    T1: N random (key, value) unit-vector pairs.
    Queries: exact keys.
    Gold: value vecs.
    """
    rng = np.random.default_rng(seed)
    keys = _rand_unit(rng, d, N)
    values = _rand_unit(rng, d, N)

    facts = []
    queries = []
    gold = {}
    for i in range(N):
        kid = f"k{i}"
        facts.append((kid, keys[i], values[i], i))
        queries.append((kid, keys[i]))
        gold[kid] = values[i]

    value_set = values.copy()
    return TaskData(
        task_name="assoc_recall",
        facts=facts,
        queries=queries,
        gold=gold,
        value_set=value_set,
        d=d,
    )


# Template sets for text tasks
_SUBJECT_TEMPLATES = [
    "The capital of {subj} is {obj}.",
    "{subj}'s official language is {obj}.",
    "The currency used in {subj} is {obj}.",
    "The president of {subj} is {obj}.",
    "The river that runs through {subj} is called {obj}.",
    "The largest city in {subj} is {obj}.",
    "The national dish of {subj} is {obj}.",
    "The main export of {subj} is {obj}.",
]

_PARAPHRASE_TEMPLATES = [
    "What is the capital of {subj}?",
    "Capital city: {subj}.",
    "{subj} capital?",
    "Name the capital of {subj}.",
    "Tell me about {subj}.",
]


def _gen_name(rng: np.random.Generator, length: int = 6) -> str:
    """Generate a random pronounceable-ish name."""
    consonants = "bcdfghjklmnpqrstvwxyz"
    vowels = "aeiou"
    name = []
    for i in range(length):
        if i % 2 == 0:
            name.append(rng.choice(list(consonants)))
        else:
            name.append(rng.choice(list(vowels)))
    return "".join(name).capitalize()


def make_text_facts(
    N: int,
    d: int = 256,
    seed: int = 0,
    paraphrase: bool = False,
    key_noise_sigma: float = 0.0,
) -> TaskData:
    """
    T2 / T3: templated text facts.
    key=subject, value=object, embedded via char-gram -> projection.
    paraphrase=True: query uses a different template than the fact.
    """
    rng = np.random.default_rng(seed)
    embed = _make_embedder(d, seed)

    subjects = [_gen_name(rng, 6 + (i % 4)) for i in range(N)]
    objects = [_gen_name(rng, 5 + (i % 3)) for i in range(N)]

    facts = []
    queries = []
    gold = {}
    for i in range(N):
        subj, obj = subjects[i], objects[i]
        tid = int(rng.integers(0, len(_SUBJECT_TEMPLATES)))
        fact_text = _SUBJECT_TEMPLATES[tid].format(subj=subj, obj=obj)
        key_text = subj  # key = subject name
        val_text = obj   # value = object name

        key_vec = embed(key_text)
        val_vec = embed(val_text)

        if key_noise_sigma > 0:
            key_vec = _add_noise(key_vec, key_noise_sigma, rng)

        kid = f"k{i}"
        facts.append((kid, key_vec, val_vec, i))
        gold[kid] = val_vec

        if paraphrase:
            ptid = int(rng.integers(0, len(_PARAPHRASE_TEMPLATES)))
            q_text = _PARAPHRASE_TEMPLATES[ptid].format(subj=subj)
        else:
            q_text = key_text

        q_vec = embed(q_text)
        if key_noise_sigma > 0 and not paraphrase:
            q_vec = _add_noise(q_vec, key_noise_sigma, rng)
        queries.append((kid, q_vec))

    return TaskData(
        task_name="paraphrase" if paraphrase else "text_facts",
        facts=facts,
        queries=queries,
        gold=gold,
        d=d,
    )


def make_updates(
    N: int,
    d: int = 256,
    seed: int = 0,
    updates_per_key: int = 2,
) -> TaskData:
    """
    T4: keys are overwritten 1-k times.
    Gold = latest value. Stale = previous values.
    facts list includes ALL writes (including updates) in order.
    """
    rng = np.random.default_rng(seed)
    n_unique_keys = max(1, N // (updates_per_key + 1))

    keys = _rand_unit(rng, d, n_unique_keys)
    facts = []
    gold = {}
    stale_values = {f"k{i}": [] for i in range(n_unique_keys)}
    t = 0
    for i in range(n_unique_keys):
        kid = f"k{i}"
        # First write
        v = _rand_unit(rng, d)
        facts.append((kid, keys[i], v, t))
        stale_values[kid].append(v)
        t += 1
        # Subsequent updates
        for _ in range(updates_per_key):
            v_new = _rand_unit(rng, d)
            facts.append((kid, keys[i], v_new, t))
            stale_values[kid].append(v_new)
            t += 1
        # Gold = latest value
        gold[kid] = stale_values[kid][-1]
        # Stale = all but last
        stale_values[kid] = stale_values[kid][:-1]

    queries = [(f"k{i}", keys[i]) for i in range(n_unique_keys)]
    return TaskData(
        task_name="updates",
        facts=facts,
        queries=queries,
        gold=gold,
        stale_values=stale_values,
        d=d,
    )


def make_distractors(
    N: int,
    d: int = 256,
    seed: int = 0,
    distractor_ratio: float = 1.0,
) -> TaskData:
    """
    T5: N target facts + N*distractor_ratio distractor facts.
    """
    rng = np.random.default_rng(seed)
    n_distractors = int(N * distractor_ratio)
    total = N + n_distractors

    keys = _rand_unit(rng, d, total)
    values = _rand_unit(rng, d, total)

    facts = []
    for i in range(total):
        kid = f"k{i}"
        facts.append((kid, keys[i], values[i], i))

    # Queries only for the target facts (first N)
    queries = [(f"k{i}", keys[i]) for i in range(N)]
    gold = {f"k{i}": values[i] for i in range(N)}

    return TaskData(
        task_name="distractors",
        facts=facts,
        queries=queries,
        gold=gold,
        value_set=values[:N],
        d=d,
    )


# ---------------------------------------------------------------------------
# Phase-2 task generators
# ---------------------------------------------------------------------------

def make_delayed_recall(
    n_targets: int = 32,
    delay: int = 16,
    d: int = 256,
    seed: int = 0,
    distractor_ratio: float = 0.0,
) -> TaskData:
    """
    Write n_targets target facts, then `delay` filler/distractor facts,
    then query the original targets.

    Tests retention over distance (decay / interference effects).
    delay in {0, 16, 64, 256} probes how CRISP and baselines forget.
    """
    rng = np.random.default_rng(seed)

    # Target facts
    target_keys = _rand_unit(rng, d, n_targets)
    target_vals = _rand_unit(rng, d, n_targets)

    # Filler/distractor facts
    n_fillers = max(0, delay) + int(n_targets * distractor_ratio)
    filler_keys = _rand_unit(rng, d, max(1, n_fillers)) if n_fillers > 0 else np.empty((0, d))
    filler_vals = _rand_unit(rng, d, max(1, n_fillers)) if n_fillers > 0 else np.empty((0, d))

    facts = []
    t = 0
    # Write targets first
    for i in range(n_targets):
        kid = f"target_{i}"
        facts.append((kid, target_keys[i], target_vals[i], t))
        t += 1

    # Write fillers (these are the "delay" between write and query)
    for j in range(n_fillers):
        kid = f"filler_{j}"
        facts.append((kid, filler_keys[j], filler_vals[j], t))
        t += 1

    # Queries: only for targets
    queries = [(f"target_{i}", target_keys[i]) for i in range(n_targets)]
    gold = {f"target_{i}": target_vals[i] for i in range(n_targets)}

    all_vals = np.concatenate([target_vals, filler_vals[:n_fillers]], axis=0) if n_fillers > 0 else target_vals
    return TaskData(
        task_name="delayed_recall",
        facts=facts,
        queries=queries,
        gold=gold,
        value_set=all_vals,
        d=d,
    )


def make_multihop(
    n_chains: int = 20,
    d: int = 256,
    seed: int = 0,
    n_hops: int = 2,
) -> TaskData:
    """
    Store chains A->B and B->C.
    Query A; identify intermediate B̂ against the value vocabulary,
    then query B̂ for C; report 2-hop accuracy.

    n_hops=1: report only 1-hop accuracy (A->B).
    n_hops=2: report 2-hop accuracy (A->B->C) via a two-stage retrieval.

    This task is evaluated by the specialized evaluate_multihop() below —
    the standard evaluate() harness only runs 1-hop queries (A->B).
    The hop2_accuracy column is computed in run_phase2.py by calling
    evaluate_multihop().

    Design honesty note: errors compound at each hop.
    """
    rng = np.random.default_rng(seed)

    # Generate chain node vectors: A, B, C for each chain.
    # Each node is a unique random unit vector.
    A_vecs = _rand_unit(rng, d, n_chains)
    B_vecs = _rand_unit(rng, d, n_chains)
    C_vecs = _rand_unit(rng, d, n_chains)

    facts = []
    t = 0
    # Write A->B links
    for i in range(n_chains):
        kid_ab = f"hop_a{i}"
        facts.append((kid_ab, A_vecs[i], B_vecs[i], t))
        t += 1

    # Write B->C links (B is both a key in hop2 and a value in hop1)
    for i in range(n_chains):
        kid_bc = f"hop_b{i}"
        facts.append((kid_bc, B_vecs[i], C_vecs[i], t))
        t += 1

    # 1-hop queries: A -> B (gold = B)
    queries = [(f"hop_a{i}", A_vecs[i]) for i in range(n_chains)]
    gold = {f"hop_a{i}": B_vecs[i] for i in range(n_chains)}

    # Full vocabulary of all B vectors (for identification at hop1)
    # and all C vectors (for hop2 gold answers), stored in value_set
    all_vals = np.concatenate([B_vecs, C_vecs], axis=0)

    task = TaskData(
        task_name="multihop",
        facts=facts,
        queries=queries,
        gold=gold,
        value_set=all_vals,
        d=d,
    )
    # Attach chain data for multi-hop evaluation
    task._A_vecs = A_vecs
    task._B_vecs = B_vecs
    task._C_vecs = C_vecs
    task._n_chains = n_chains
    return task


def evaluate_multihop(memory_obj, task) -> dict:
    """
    Specialized evaluator for multihop tasks.
    Returns hop1_accuracy and hop2_accuracy.

    Hop1: query A, identify nearest B from B_vecs vocabulary.
    Hop2: use nearest-B key vector to query memory, identify nearest C.
    Error compounds — report honestly.
    """
    import time
    d = task.d
    A_vecs = task._A_vecs
    B_vecs = task._B_vecs
    C_vecs = task._C_vecs
    n_chains = task._n_chains

    hop1_correct = 0
    hop2_correct = 0
    hop1_cosines = []
    hop2_cosines = []
    query_times = []

    for i in range(n_chains):
        # Hop 1: query A_i, get predicted B
        kid_a = f"hop_a{i}"
        t0 = time.perf_counter()
        pred_b = memory_obj.query(A_vecs[i], kid_a)
        query_times.append(time.perf_counter() - t0)

        # Normalize predicted B
        pred_b_norm = pred_b / (np.linalg.norm(pred_b) + 1e-12)

        # Identify nearest B from vocabulary
        sims_b = B_vecs @ pred_b_norm  # (n_chains,)
        best_b_idx = int(np.argmax(sims_b))
        hop1_correct += int(best_b_idx == i)
        hop1_cosines.append(float(sims_b[i]))  # cosine to true B

        # Hop 2: query using the IDENTIFIED B vector (not the predicted raw output)
        # This is what an LLM-like system would do: snap to vocabulary then re-query
        identified_b_vec = B_vecs[best_b_idx]
        kid_b = f"hop_b{best_b_idx}"
        t0 = time.perf_counter()
        pred_c = memory_obj.query(identified_b_vec, kid_b)
        query_times.append(time.perf_counter() - t0)

        pred_c_norm = pred_c / (np.linalg.norm(pred_c) + 1e-12)
        sims_c = C_vecs @ pred_c_norm  # (n_chains,)
        best_c_idx = int(np.argmax(sims_c))
        hop2_correct += int(best_c_idx == i)
        hop2_cosines.append(float(sims_c[i]))

    return {
        "hop1_accuracy": float(hop1_correct / n_chains),
        "hop2_accuracy": float(hop2_correct / n_chains),
        "hop1_mean_cosine": float(np.mean(hop1_cosines)),
        "hop2_mean_cosine": float(np.mean(hop2_cosines)),
        "mean_query_time_s": float(np.mean(query_times)) if query_times else 0.0,
    }


def make_conversation_timeline(
    n_turns: int = 64,
    update_rate: float = 0.3,
    distractor_rate: float = 1.0,
    d: int = 256,
    seed: int = 0,
) -> TaskData:
    """
    A stream of conversational facts (entity->attribute=value) over turns.
    Mid-stream UPDATES/contradictions and distractor turns.
    At the end: query a mix of stable and updated entities.

    update_rate: fraction of turns that update a previously-seen entity.
    distractor_rate: ratio of distractor-to-target entities.

    Realistic episodic recall + update handling.
    Stale values are tracked per-entity for stale_suppression metric.
    """
    rng = np.random.default_rng(seed)

    n_entities = max(4, int(n_turns * 0.4))  # unique entities
    n_distractors = max(0, int(n_entities * distractor_rate))

    # Entity vectors: each entity has a stable key vector (embedding of entity name)
    entity_keys = _rand_unit(rng, d, n_entities)
    entity_ids = [f"ent_{i}" for i in range(n_entities)]

    # Distractor entities (never queried)
    dist_keys = _rand_unit(rng, d, max(1, n_distractors)) if n_distractors > 0 else np.empty((0, d))

    facts = []
    # Track current value for each entity (for updates)
    entity_current_val: dict = {}
    stale_values: dict = {eid: [] for eid in entity_ids}
    t = 0

    # First pass: write initial values for all entities
    for i, eid in enumerate(entity_ids):
        v = _rand_unit(rng, d)
        entity_current_val[eid] = (entity_keys[i], v)
        stale_values[eid].append(v)  # first value will become stale if updated
        facts.append((eid, entity_keys[i], v, t))
        t += 1

    # Write distractor facts interspersed
    for j in range(n_distractors):
        did = f"dist_{j}"
        v_d = _rand_unit(rng, d)
        facts.append((did, dist_keys[j], v_d, t))
        t += 1

    # Update pass: simulate mid-stream contradictions
    n_updates = max(1, int(n_entities * update_rate))
    update_order = rng.permutation(n_entities)[:n_updates]
    for i in update_order:
        eid = entity_ids[i]
        v_new = _rand_unit(rng, d)
        kv = entity_current_val[eid][0]
        # Stale: old current value
        stale_values[eid].append(entity_current_val[eid][1])
        entity_current_val[eid] = (kv, v_new)
        facts.append((eid, kv, v_new, t))
        t += 1

    # More distractor facts after updates
    for j in range(n_distractors):
        did = f"dist2_{j}"
        v_d = _rand_unit(rng, d)
        facts.append((did, dist_keys[j % max(1, n_distractors)], v_d, t))
        t += 1

    # Gold = latest value per entity; stale = all previous values
    gold = {}
    final_stale = {}
    for eid in entity_ids:
        kv, latest_v = entity_current_val[eid]
        gold[eid] = latest_v
        # Stale = all but the very latest
        sv = stale_values[eid]
        # Remove the last entry (which is the latest) from stale
        if len(sv) > 1:
            final_stale[eid] = sv[:-1]
        else:
            final_stale[eid] = []  # never updated — no stale values

    # Queries: all entities
    queries = [(eid, entity_current_val[eid][0]) for eid in entity_ids]

    all_vals = np.stack([entity_current_val[eid][1] for eid in entity_ids])
    return TaskData(
        task_name="conversation_timeline",
        facts=facts,
        queries=queries,
        gold=gold,
        stale_values=final_stale,
        value_set=all_vals,
        d=d,
    )


def _perturb_key_string(name: str, noise_level: float, rng: np.random.Generator) -> str:
    """
    Return a perturbed version of `name` mimicking realistic key noise:
    typos (character substitutions), case changes, extra spaces, abbreviation.

    noise_level in [0, 1]: 0 = no change, 1 = heavy perturbation.
    """
    if noise_level <= 0:
        return name

    chars = list(name)
    n = len(chars)
    n_ops = max(1, int(noise_level * n))

    for _ in range(n_ops):
        op = rng.integers(0, 4)
        idx = int(rng.integers(0, n))
        if op == 0:
            # Random character substitution (typo)
            chars[idx] = rng.choice(list(string.ascii_lowercase))
        elif op == 1:
            # Case flip
            chars[idx] = chars[idx].swapcase()
        elif op == 2 and n > 3:
            # Delete a character (abbreviation)
            chars.pop(idx)
            n -= 1
        elif op == 3:
            # Insert a space (splitting)
            if 0 < idx < n:
                chars.insert(idx, " ")
                n += 1

    return "".join(chars)


def make_noisy_entity_names(
    n: int = 32,
    key_noise_level: float = 0.1,
    d: int = 256,
    seed: int = 0,
) -> TaskData:
    """
    Realistic key-string noise task.

    Entities are written using their CANONICAL name string as keyid.
    Queries use a PERTURBED version of the name string.

    CRISP hashes the keyid string to cell indices (_cells_for_key),
    so a perturbed query string hashes to DIFFERENT cells and CRISP
    will likely MISS entirely (recall ~ 0 at high noise_level).

    VectorRetrieval / SlidingWindow match by embedding similarity of
    the key vectors, which are embedded from the name string using
    char-gram hashing — perturbed names share many n-grams and land
    close in embedding space, so cosine top-1 is robust.

    This is the key honest finding: CRISP hash-addressing is brittle to
    key-string noise; vector retrieval is robust. Report it, don't hide it.
    """
    rng = np.random.default_rng(seed)
    embed = _make_embedder(d, seed)

    # Generate entity names (canonical)
    canonical_names = [_gen_name(rng, 6 + (i % 4)) for i in range(n)]

    facts = []
    queries = []
    gold = {}

    for i, cname in enumerate(canonical_names):
        # Value: embed a distinct phrase for each entity
        val_name = _gen_name(rng, 5 + (i % 3))
        key_vec = embed(cname)       # canonical key embedding
        val_vec = embed(val_name)

        kid = cname  # keyid = canonical name string
        facts.append((kid, key_vec, val_vec, i))
        gold[kid] = val_vec

        # Query key: perturbed name string
        perturbed_name = _perturb_key_string(cname, key_noise_level, rng)
        q_vec = embed(perturbed_name)
        # CRITICAL: query keyid is the PERTURBED string, not canonical
        # This causes CRISP to look in WRONG cells (hash mismatch).
        # VectorRetrieval does cosine on q_vec vs stored key_vecs — more robust.
        queries.append((perturbed_name, q_vec))

    all_vals = np.stack([gold[cname] for cname in canonical_names])
    return TaskData(
        task_name="noisy_entity_names",
        facts=facts,
        queries=queries,
        gold={perturbed: gold[cname] for perturbed, cname in
              zip([q[0] for q in queries], canonical_names)},
        value_set=all_vals,
        d=d,
    )


# ---------------------------------------------------------------------------
# Extended paraphrase templates (enriched)
# ---------------------------------------------------------------------------

_PARAPHRASE_TEMPLATES_EXT = [
    "What is the capital of {subj}?",
    "Capital city: {subj}.",
    "{subj} capital?",
    "Name the capital of {subj}.",
    "Tell me about {subj}.",
    "Which city is the capital of {subj}?",
    "{subj} — what is its capital?",
    "The capital of {subj} is what city?",
    "Regarding {subj}: capital?",
    "Identify the capital city of {subj}.",
]


# ---------------------------------------------------------------------------
# Unified factory
# ---------------------------------------------------------------------------

def make_confusable_entities(
    n_entities: int = 32,
    gap: float = 0.5,
    key_noise_level: float = 0.1,
    confusable_fraction: float = 0.5,
    d: int = 256,
    seed: int = 0,
) -> TaskData:
    """
    Confusable-entities task for PM-CRISP evaluation.

    Entities form two types:
    - CONFUSABLE PAIRS: two distinct entities with DIFFERENT values whose name
      strings differ by only a few characters (controlled by `gap`). Smaller gap
      = more similar key embeddings = harder to separate.
    - ISOLATED entities: each has a clearly distinct name.

    Parameters
    ----------
    n_entities : int
        Total number of entities (including confusable ones).
    gap : float
        Controls how similar confusable-pair name strings are.
        gap=1.0 (large): names differ by ~50% of characters -> embeddings well separated.
        gap=0.5 (medium): names differ by ~25% of characters.
        gap=0.1 (small): names differ by ~10% of characters -> embeddings nearly identical.
        Implemented as the fraction of characters substituted in the partner name.
    key_noise_level : float
        Perturbation applied to query keys (mimics typos in query at recall time).
        Same _perturb_key_string as noisy_entity_names.
    confusable_fraction : float
        Fraction of entities that form confusable pairs (must be even count).
    d : int
        Embedding dimension.
    seed : int
        RNG seed.

    Returns
    -------
    TaskData with extra attributes:
        .confusable_partner: dict keyid -> partner keyid (for collision measurement)
        .gap: float (stored for analysis)

    Queries
    -------
    For each entity:
    (a) exact key (noise=0)
    (b) typo'd key (perturbed by key_noise_level)
    Both query types are included; query keyid uses the perturbed name string for
    (b) so embedding addressing sees the noisy variant.

    Gold: each entity's own distinct value vec.
    Collision: retrieving the confusable PARTNER's value instead of the correct one.
    """
    rng = np.random.default_rng(seed)
    embed = _make_embedder(d, seed)

    n_confusable_pairs = max(1, int(n_entities * confusable_fraction) // 2)
    n_confusable = n_confusable_pairs * 2
    n_isolated = n_entities - n_confusable

    # --- Generate base names ---
    canonical_names = []
    for i in range(n_entities):
        name = _gen_name(rng, 7 + (i % 3))
        canonical_names.append(name)

    # --- Create confusable pairs by perturbing partner names ---
    # For pair (2k, 2k+1): entity 2k+1's name is a controlled perturbation of 2k's
    confusable_names = list(canonical_names)  # copy; we'll modify partner names
    confusable_partner_map = {}   # keyid -> partner keyid

    for pair_idx in range(n_confusable_pairs):
        i_a = pair_idx * 2
        i_b = pair_idx * 2 + 1
        name_a = canonical_names[i_a]

        # Build a partner name that shares structure with name_a but differs by `gap`
        # gap controls fraction of characters to substitute
        chars_b = list(name_a)
        n_subs = max(1, int(gap * len(chars_b)))
        # Substitute n_subs characters at random positions
        positions = rng.choice(len(chars_b), size=min(n_subs, len(chars_b)),
                                replace=False)
        for pos in positions:
            # Substitute with a random letter, ensuring it differs
            orig = chars_b[pos].lower()
            candidates = [c for c in string.ascii_lowercase if c != orig]
            chars_b[pos] = rng.choice(candidates)
        name_b = "".join(chars_b).capitalize()
        confusable_names[i_b] = name_b

        name_a_id = f"ent_{i_a}"
        name_b_id = f"ent_{i_b}"
        confusable_partner_map[name_a_id] = name_b_id
        confusable_partner_map[name_b_id] = name_a_id

    # --- Embed all entities and generate DISTINCT values ---
    facts = []
    gold = {}
    value_set_list = []
    entity_names_final = {}  # keyid -> name string

    val_vectors = {}  # keyid -> val_vec
    for i in range(n_entities):
        kid = f"ent_{i}"
        name = confusable_names[i]
        entity_names_final[kid] = name
        key_vec = embed(name)
        # Value: embed a random distinct value phrase (independent of name)
        val_name = _gen_name(rng, 5 + (i % 4))
        val_vec = embed(val_name)
        facts.append((kid, key_vec, val_vec, i))
        gold[kid] = val_vec
        val_vectors[kid] = val_vec
        value_set_list.append(val_vec)

    value_set = np.stack(value_set_list)

    # --- Generate queries: (a) exact, (b) typo'd ---
    queries_exact = []
    queries_noisy = []

    for i in range(n_entities):
        kid = f"ent_{i}"
        name = entity_names_final[kid]
        key_vec = embed(name)

        # (a) exact query
        queries_exact.append((kid, key_vec))

        # (b) noisy query: perturb the name string
        if key_noise_level > 0:
            noisy_name = _perturb_key_string(name, key_noise_level, rng)
        else:
            noisy_name = name
        noisy_key_vec = embed(noisy_name)
        # Use noisy name as keyid so hash-based methods see the wrong hash
        noisy_kid = noisy_name if noisy_name != name else f"{kid}_noisy"
        queries_noisy.append((noisy_kid, noisy_key_vec))

    # Interleave: exact first then noisy (enables split analysis)
    queries = queries_exact + queries_noisy

    # Gold for noisy queries: map noisy_kid -> same gold as canonical kid
    gold_combined = dict(gold)
    for i, (noisy_kid, _) in enumerate(queries_noisy):
        true_kid = f"ent_{i}"
        gold_combined[noisy_kid] = gold[true_kid]

    task = TaskData(
        task_name="confusable_entities",
        facts=facts,
        queries=queries,
        gold=gold_combined,
        value_set=value_set,
        d=d,
    )
    # Attach extra metadata for collision analysis
    task.confusable_partner = confusable_partner_map
    task.gap = gap
    task.n_confusable_pairs = n_confusable_pairs
    task.entity_names = entity_names_final
    task.val_vectors = val_vectors
    # Index mapping: keyid -> index in value_set (for false_positive_collision_rate)
    task.entity_index = {f"ent_{i}": i for i in range(n_entities)}
    # For noisy queries, map back to entity index via original canonical kid
    task.noisy_to_canonical = {
        queries_noisy[i][0]: f"ent_{i}" for i in range(n_entities)
    }
    return task


def make_task(
    task_name: str,
    N: int,
    d: int = 256,
    seed: int = 0,
    distractor_ratio: float = 0.0,
    key_noise_sigma: float = 0.0,
    updates_per_key: int = 2,
    # Phase-2 parameters
    delay: int = 0,
    n_chains: int = 20,
    n_hops: int = 2,
    n_turns: int = 64,
    update_rate: float = 0.3,
    distractor_rate: float = 1.0,
    key_noise_level: float = 0.0,
    # confusable_entities parameters
    gap: float = 0.5,
    confusable_fraction: float = 0.5,
) -> TaskData:
    """Factory for all task types (Phase-1 and Phase-2)."""
    if task_name == "assoc_recall":
        return make_assoc_recall(N=N, d=d, seed=seed)
    elif task_name == "text_facts":
        return make_text_facts(N=N, d=d, seed=seed, paraphrase=False,
                               key_noise_sigma=key_noise_sigma)
    elif task_name == "paraphrase":
        return make_text_facts(N=N, d=d, seed=seed, paraphrase=True,
                               key_noise_sigma=key_noise_sigma)
    elif task_name == "updates":
        return make_updates(N=N, d=d, seed=seed, updates_per_key=updates_per_key)
    elif task_name == "distractors":
        return make_distractors(N=N, d=d, seed=seed,
                                distractor_ratio=distractor_ratio)
    # Phase-2 tasks
    elif task_name == "delayed_recall":
        return make_delayed_recall(
            n_targets=N, delay=delay, d=d, seed=seed,
            distractor_ratio=distractor_ratio,
        )
    elif task_name == "multihop":
        return make_multihop(n_chains=N, d=d, seed=seed, n_hops=n_hops)
    elif task_name == "conversation_timeline":
        return make_conversation_timeline(
            n_turns=n_turns, update_rate=update_rate,
            distractor_rate=distractor_rate, d=d, seed=seed,
        )
    elif task_name == "noisy_entity_names":
        return make_noisy_entity_names(
            n=N, key_noise_level=key_noise_level, d=d, seed=seed,
        )
    elif task_name == "confusable_entities":
        return make_confusable_entities(
            n_entities=N, gap=gap, key_noise_level=key_noise_level,
            confusable_fraction=confusable_fraction, d=d, seed=seed,
        )
    else:
        raise ValueError(f"Unknown task: {task_name}")
