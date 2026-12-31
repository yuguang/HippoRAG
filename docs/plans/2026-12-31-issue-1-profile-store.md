# Profile Q&A Library Implementation Plan

> Executed inline by the implementing agent (superpowers:executing-plans, no sub-agents). Steps use checkbox syntax.

**Goal:** A `hipporag.profiles` package that keeps one HippoRAG index per profile, replaces it safely, and answers questions about it.

**Architecture:** `ProfileStore` (repository) owns versioned directories, a bounded LRU pool of loaded instances, one lock per profile and one file lock on the root. `ProfileQA` (facade) maps retrieved passages back to document ids, writes answers and queues builds on one thread.

**Tech Stack:** Python 3.10, Pydantic 2, filelock, the existing `HippoRAG` class, `unittest`.

**Spec:** https://github.com/yuguang/HippoRAG/issues/1

## Global Constraints

- New package only. No change to `HippoRAG.py`, `mcp_server.py`, dependencies or existing tests.
- Keys match `^[a-z0-9][a-z0-9_-]{0,79}$`. Parquet vector store only.
- `import hipporag.profiles` needs neither `fastapi` nor `mcp`.
- Tests use fake models and the real `HippoRAG`; no network. Each states `protects=…; fails_when=…; no_claim=…`.
- Test count: 9 in `test_profiles_store.py`, 5 in `test_profiles_service.py`.

## Design decisions the spec leaves open

- On disk: `<root>/.lock`; `<profile>/current.json` = `{version, digest, models:{llm,embedding}, documents:{id:{chunk,metadata}}, usage}`; `<profile>/status.json` = `{error, usage}`, removed by the next successful or no-op sync. No document text in either.
- A build first constructs an instance on the empty `v<N+1>` to learn the model names. Same digest and models: discard it. Same models only: discard, copy the current version (without `llm_cache`, `*.lock`, `*.tmp`, which queries may be writing), construct again.
- The built instance is closed before `llm_cache` is removed; queries load a fresh one.
- `index` gets plain texts. A build fails unless the stored chunk texts equal the desired texts (a custom preprocessor would break the id mapping).
- Loading the current version with a factory whose models differ from `current.json` raises `ProfileNotIndexed` instead of searching an empty working directory. A factory that reads `../current.json` can serve the old version after a restart.
- Stale `v*` directories (crash leftovers) are deleted at store start-up and before each build.
- `Usage` comes from the metadata returned by `rag.openie.batch_openie` on the build instance; cache hits are not counted.
- Build instances are not counted in `max_open`.

## Review Focus

1. Restart after a failed or interrupted build: the failure is still reported, leftovers go (test 6).
2. Second `sync`/`drop` during a build: `ProfileBusy`, queries unaffected (tests 13, 10).
3. Restart with another embedding model: clear error or old version, never silently empty results (test 13).
4. Empty sync and `drop`: profile gone from disk (test 5).
5. A model citing an id that was not returned, or several ids in one bracket (test `ask`).

---

### Task 1: Models

**Files:** Create `src/hipporag/profiles/{__init__,models}.py`; test `tests/test_profiles_store.py`.

**Produces:** the classes of the issue's `models.py` block, `frozen=True`, `Document.id/text` `min_length=1`.

- [ ] Write the test-2 key validation test; run `python -m unittest test_profiles_store`; expect `ModuleNotFoundError: hipporag.profiles`.
- [ ] Implement models; re-run.

### Task 2: Store

**Files:** Create `src/hipporag/profiles/store.py`; test `tests/test_profiles_store.py`.

**Produces:** `ProfileStore(root, factory, max_open=4)` with `status`, `open`, `sync`, `drop`, `close`, private `_documents(key) -> dict[chunk_id, tuple[list[id], metadata]]`; module function `check_documents(docs) -> list[Document]` (sorted by id, `ValueError` on duplicates).

- [ ] Write the nine tests (criteria 1-6, 9, 12, 13), each against real `HippoRAG` with fake LLM, embedding and OpenIE; run, expect import failure for `ProfileStore`.
- [ ] Implement; run until green.

Locking: one `Condition` guards profiles, pool, writers and the closed flag. Order is profile lock, then condition. A query holds its profile lock, then waits for a pool slot; slot holders never wait on another profile, so exhaustion cannot deadlock. `sync`/`drop` mark the key in the writer set (`ProfileBusy` if marked); only the swap or removal takes the profile lock. `close` sets closed, waits for writers and in-use instances, closes the pool, releases the root lock (`thread_local=False`).

### Task 3: Service

**Files:** Create `src/hipporag/profiles/service.py`; test `tests/test_profiles_service.py`.

**Consumes:** Task 2. **Produces:** `ProfileQA(store)` with `evidence`, `ask`, `sync`, `status`, `drop`, `close`.

- [ ] Write the five tests (criteria 7, 8, 10, 11, `ask` citations); run, expect import failure for `ProfileQA`.
- [ ] Implement; run until green.

`ask` searches with `history[-2:] + [question]` and calls `qa_llm.infer` while still inside `store.open`. `cited` = returned ids appearing inside square brackets (alone or comma/semicolon separated), in order of first appearance. `sync` validates in the caller's thread, raises `ProfileBusy` if the key is pending or building, and returns state `building`.

### Task 4: Verify and ship

- [ ] `python -m unittest discover -s tests` passes.
- [ ] Thread tests pass 20 times in a row.
- [ ] Re-read the diff against the 15 criteria; commit with `Closes #1`; push; open the PR on `yuguang/HippoRAG`.
