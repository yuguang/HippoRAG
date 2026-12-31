# Per-Step Model Configuration Implementation Plan

> **For agentic workers:** executed inline with superpowers:test-driven-development; no subagents. Steps use checkbox syntax.

**Goal:** A `models` section in the pages config picks the extraction, filter, answer and embedding models, and `hipporag-profiles --config` serves with them.

**Architecture:** One new module, `profiles/model_config.py`: frozen Pydantic settings that map to `BaseConfig`, `index_id()`, `open_store()` and a private `HippoRAG` subclass that adds the filter and answer LLMs. `api.main` gains `--config`.

**Tech Stack:** Python 3.10, Pydantic 2, unittest, `http.server` as the model stand-in.

**Spec:** https://github.com/yuguang/HippoRAG/issues/7

## Global Constraints

- All settings models: frozen, `extra="forbid"`; fields and defaults exactly as in the spec.
- `api_key_env` matches `^[A-Za-z_][A-Za-z0-9_]*$`; no key value in the config or under the storage root.
- `index_id()` = first 12 hex of SHA-256 of `json.dumps(settings, sort_keys=True, separators=(",", ":"))`; extraction `name, base_url, temperature, ner_max_tokens, triple_max_tokens, response_format`; embedding `name, provider, base_url, max_seq_len`.
- Store folder `<root>/models-<index_id>/`, with `models.json` holding those settings.
- No change to `HippoRAG.py`, `rerank.py`, `ProfileStore`, existing tests or CI.
- Every test docstring states `protects=…; fails_when=…; no_claim=…`. Made-up keys, local stand-in server only.

## Review Focus

- `"temperature": 0` written out and the default must give one folder (criterion 6 test).
- A `base_url` with a password or `?api_key=` would reach `models.json`: rejected at load (criterion 7 test).
- A model server that echoes the key in an embedding error would reach `status.json`: redacted (criterion 8 test).
- A rejected key-like value must not be printed by the CLI (criterion 10 test).
- Changing only the answer model name at the same address must not hit the old cache entry (criterion 4 test).

## Decisions where the spec is silent

- `name` must be non-empty and `max_seq_len` at least 1; `base_url` must be an HTTP(S) URL without credentials, query or fragment.
- `temperature` is stored as a float, the default included.
- `examples/pov_pages.json` gets a runnable all-OpenAI section; the README shows the spec's self-hosted one.

---

### Task 1: Settings, mapping and `index_id` (criteria 6, 7)

**Files:** Create `src/hipporag/profiles/model_config.py`, `tests/test_profiles_model_config.py`; modify `profiles/pages.py`, `profiles/__init__.py`.

**Interfaces:**
- Produces: `LLMSettings`, `ExtractionSettings`, `EmbeddingSettings`, `ModelsConfig` with `index_id() -> str`; `_config_fields() -> dict` on each settings model (BaseConfig keyword arguments); `PagesConfig.models`.

- [ ] Write `test_index_id_follows_exactly_the_index_settings` and `test_bad_settings_raise_when_the_file_loads`.
- [ ] Run `.venv/bin/python -m unittest test_profiles_model_config` from `tests/` with `PYTHONPATH` unset (editable install); expect ImportError of `ModelsConfig`.
- [ ] Implement; each settings model validates by building `BaseConfig(**self._config_fields())`. Run; expect pass.

### Task 2: `open_store` and the instance (criteria 1-5, 8, 9)

**Interfaces:**
- Produces: `ModelsConfig.open_store(root: Path, max_open: int = 4) -> ProfileStore`; private `_ModelHippoRAG(models: ModelsConfig, save_dir: Path)`.

- [ ] Write the stand-in server `ModelServer` and `test_without_models_every_job_uses_the_defaults`, `test_null_filter_and_answer_use_the_extraction_model`, `test_every_client_is_closed_also_after_a_failed_construction`, `test_each_job_reaches_its_own_server_with_its_model_and_key`, `test_filter_and_answer_changes_reuse_the_index`, `test_index_model_changes_open_another_folder`, `test_no_key_value_is_written_under_the_root`.
- [ ] Run; expect `AttributeError: ... 'open_store'`.
- [ ] Implement. Extra LLMs use `_get_llm_class` with the same `save_dir`; `close()` closes them in `finally`; `__init__` closes on any failure; `index()` redacts key values from errors. Run; expect pass.

### Task 3: `--config` (criteria 10, 11)

**Files:** Modify `profiles/api.py` (`main`); create `tests/test_profiles_config_cli.py`.

- [ ] Write `test_config_serves_its_models_and_rejects_bad_input_before_binding`.
- [ ] Run; expect `unrecognized arguments: --config`.
- [ ] Implement: model flags default to `None`; `parser.error` for a flag clash or an unloadable file, printing field and message only. Run it and `test_profiles_api`; expect pass.

### Task 4: Example, README, verification, PR (criteria 12, 13)

- [ ] Add `models` to `examples/pov_pages.json` and a README subsection (fields, `--config`, what makes a new index).
- [ ] `python -m unittest discover -s tests` on Python 3.10; commit (`Closes #7`), push, PR against `yuguang/HippoRAG`, enable auto-merge.
