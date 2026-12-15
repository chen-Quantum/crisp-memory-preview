# What the CRISP benchmark measures

## Storage accounting

The CRISP bank holds 256 float64 entries per cell. Its 21-cell configuration uses 43,008 bytes for the array. The implementation also retains 93 key vectors and 93 current value vectors in the fact directory. Their numerical payload alone occupies another 380,928 bytes. Python objects, the value vocabulary, decoder caches, embeddings and any anchors add further overhead. The `mem_bytes()` method reports only the bank. A retrieval baseline that pays for every key-value pair under its own cap uses a different accounting convention. To make a memory-efficiency claim, count all retained state and compare methods at matched total bytes.

## Key resolution and answer vocabulary

The fixture supplies the key ID even for typos and paraphrases. The hash-based decoder can recover a known key from its directory while ignoring the surface text. Distinct IDs can still share cells. With embedding-based addressing, different attributes of the same entity can share both an embedding and a cell set. Performance on this fixture measures recall given a resolved key. Free-form semantic retrieval and entity resolution remain open.

The value codebook contains every candidate string, including earlier answers. Selecting the closest entry measures closed-vocabulary decoding. This experiment does not test open-ended generation, a language model or a transformer cache.

## Small, dependent samples

The paired diagnostic reuses 16 histories and the same background stream across three random projections. The 48 outcomes per bank size are dependent. Even the broader 254-query set contains multiple queries about the same keys. Differences in aggregate counts describe these runs and should not be treated as independent observations or as population-level effects.

## Earlier reports

The previous evaluation scored 47 queries against outdated answers after all updates. That mismatch explains the oracle's earlier 207/254 score. The [current protocol](README.md#reproduce-the-broader-evaluation) uses the last write per resolved key. Hash assignments also changed, so only results from the same protocol and revision should be compared. Rebuild a bank from events before using the new hash with an older checkpoint.
