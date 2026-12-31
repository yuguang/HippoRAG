# Profile Q&A HTTP API Implementation Plan

> **For agentic workers:** executed inline with superpowers:test-driven-development; no subagents. Steps use checkbox syntax.

**Goal:** Serve the profile library (issue #1) over HTTP with FastAPI and a `hipporag-profiles` command.

**Architecture:** One module, `profiles/api.py`: `create_app` over a `ProfileQA`, `make_factory` for `ProfileStore`, and `main()`. Authentication and the body limit live in a custom `APIRoute` class on the `/v1` router, so they run before FastAPI reads or parses the body, only for `/v1` routes, and also when the app is mounted under a prefix.

**Tech Stack:** FastAPI 0.162.x, Uvicorn 0.54.x, Pydantic 2, unittest.

**Spec:** https://github.com/yuguang/HippoRAG/issues/2

## Global Constraints

- `create_app(service: ProfileQA, token: str | None = None, max_body_bytes: int = 10_000_000) -> FastAPI` and `main()`.
- Codes: 401 `unauthorized`, 404 `not_indexed`, 409 `building`, 413 `too_large`, 502 `model_error`. Body `{"detail": {"code": str, "message": str}}` except 422. Messages never contain document text or keys.
- `question` 1 to 4,000 characters; `top_k` 1 to 200, default 10; `history` default [].
- Routes are plain `def`; lifespan closes the service.
- `hipporag-profiles --root DIR [--host 127.0.0.1] [--port 8791] [--llm_name gpt-4o-mini] [--embedding_name text-embedding-3-small]`; one worker, no worker option; token from `HIPPORAG_PROFILES_TOKEN`; non-loopback host without it exits.
- Extra `profiles = ["fastapi>=0.162,<0.163", "uvicorn>=0.54,<0.55"]` in `pyproject.toml` and `setup.py`.
- Every test docstring states `protects=…; fails_when=…; no_claim=…`.
- `import hipporag.profiles` works without fastapi: `__init__.py` does not import `api`.
- No change to algorithm code or existing tests. CI: only the install line becomes `-e '.[profiles]'`.

## Review Focus

- A request without a token but with broken JSON: 401, not 422 (auth test).
- A large body on GET or DELETE, which never read it: 413 (body limit test).
- Duplicate document ids: 422, not 502 (422 test).
- Changed models plus restart: the old version still answers over HTTP (factory test).
- Empty `HIPPORAG_PROFILES_TOKEN` with `--host 0.0.0.0`: refused (command test).

---

### Task 1: Routes, errors and lifespan

**Files:** Create `src/hipporag/profiles/api.py`, `tests/test_profiles_api.py`; modify `pyproject.toml`, `setup.py`, `.github/workflows/tests.yml`.

**Interfaces:**
- Produces: `create_app(...)`; request models `SyncRequest{documents: list[Document]}` (unique ids), `EvidenceRequest{question, top_k=10}`, `AskRequest(EvidenceRequest){history: list[str] = []}`.

- [ ] Write tests with a recording `FakeService` and `TestClient`:
  - `test_each_route_returns_its_success_status_and_body`: 200 `{"status":"ok"}`, 200 status, 202 status, 204 empty, 200 `Evidence`, 200 `Answer`; arguments reach the service (`top_k=10`, `history=[]`).
  - `test_listed_errors_have_their_status_and_body`: 404 `not_indexed`, 409 `building` (PUT, DELETE), 502 `model_error` (evidence, ask) with the exception text in `assertLogs` and not in the body.
  - `test_invalid_input_is_422_without_echoing_it`: bounds of `question`/`top_k`, bad key, duplicate ids, malformed JSON; no `input` in the body; 4000/200 accepted.
  - `test_lifespan_closes_the_service_once`.
- [ ] Run `python -m unittest test_profiles_api` from `tests/`; expect ImportError of `hipporag.profiles.api`.
- [ ] Implement `create_app`: `APIRouter(prefix="/v1/{namespace}/{profile_id}")`, path parameters constrained by `models._NAME_PATTERN`, handlers for `ProfileNotIndexed` and `ProfileBusy`, `try/except` around evidence and ask for 502, a `RequestValidationError` handler that returns only `type`, `loc`, `msg`.
- [ ] Add the extra, the script entry and the CI install line. Run; expect pass.

### Task 2: Authentication and body limit

**Interfaces:**
- Produces: private `_guarded_route(token: str | None, max_body_bytes: int) -> type[APIRoute]`.

- [ ] Write tests:
  - `test_every_v1_route_needs_the_token`: missing, wrong, wrong scheme, non-ASCII bytes give 401 with `WWW-Authenticate: Bearer`; service not called; bad JSON without token is 401; `/health` 200; also under `Mount("/prefix")`.
  - `test_body_over_the_limit_is_413_on_every_v1_route`: five routes; a body of exactly the limit is accepted.
  - `test_chunked_body_is_cut_off_at_the_limit`: ASGI `receive` that never ends; assert 413 and the number of chunks read is `limit // size + 1`.
  - `test_chunked_body_without_content_length_is_413_over_a_socket`: real Uvicorn, chunked `http.client` request.
- [ ] Run; expect 200/422 where 401/413 are expected.
- [ ] Implement the route class: check `hmac.compare_digest(header_bytes, token_bytes)`, then `Content-Length`, then accumulate `request.stream()` up to the limit and set `request._body`. Run; expect pass.

### Task 3: Command

**Interfaces:**
- Produces: `main(argv: Sequence[str] | None = None) -> None`, `make_factory(llm_name: str, embedding_name: str) -> Callable[[Path], HippoRAG]`.

- [ ] Write tests: `test_open_host_without_token_exits_before_binding` (subprocess, empty and unset token; root not created; `uvicorn.run` not called in process); `test_loopback_or_token_starts_one_worker` (127.0.0.1, 127.0.0.2, ::1, localhost without token; 0.0.0.0 with token; `workers=1`, defaults); `test_slow_evidence_does_not_delay_health` (real Uvicorn, blocked evidence, `/health` under 1 s).
- [ ] Run; expect `main` missing. Implement; loopback is `localhost` or `ipaddress.ip_address(host).is_loopback`, checked before the store is created. Run; expect pass.

### Task 4: Factory with the real store

- [ ] Write `test_put_poll_evidence_delete_with_the_real_store` (+1 integration) and `test_old_models_keep_answering_after_a_restart_until_the_rebuild_ends`, faking only `_get_llm_class`, `_get_embedding_model_class` and `OpenIE` in `hipporag.HippoRAG` with the fakes from `test_profiles_store`.
- [ ] Run; expect `make_factory` missing (written before Task 3's implementation of it). Implement: a fresh `BaseConfig` per path, `vector_store_type="parquet"`; if `path.parent/"current.json"` records `path.name` as live, use its `models`. Run; expect pass.

### Task 5: README, verification, PR

- [ ] README section: install, start, one sync, one evidence call.
- [ ] Run README commands against a local fake OpenAI-compatible endpoint with a dummy key.
- [ ] Full suite with and without fastapi; concurrency tests 20 times.
- [ ] Commit (`Closes #2`), push, open the PR against `yuguang/HippoRAG`.
