# POV Page Loader Implementation Plan

> **For agentic workers:** executed inline with superpowers:test-driven-development; no subagents. Steps use checkbox syntax.

**Goal:** Turn POV pages, and optionally the full text of their sources, into `Document`s for `ProfileStore`.

**Architecture:** One new module, `profiles/pages.py`: a Pydantic config, a line-based page parser, a passage splitter, a fetcher that runs a configured command and records results by URL hash, and `load_page`, which only reads local files.

**Tech Stack:** Python 3.10 standard library, Pydantic 2, unittest.

**Spec:** https://github.com/yuguang/HippoRAG/issues/6

## Global Constraints

- `pages.py` imports only the standard library, Pydantic and `.models`.
- `PagesConfig` (frozen, `extra="forbid"`): `pages_dir`, `sources_dir`, `namespace`, `index_sources: StrictBool = False`, `max_source_chars: int | None = 200_000` (>= 1), `chunk_chars: int = 1500` (>= 200), `fetch_command: list[str] = []`, `fetch_cwd: Path | None = None`; `load(path)`, `key(slug)`.
- `SkippedSource{code, url, reason: "refused" | "too_long"}`, `LoadedPage{documents, skipped}`, `fetch_sources(config, slug, retry_refused=False) -> None`, `load_page(config, slug) -> LoadedPage`.
- IDs `intro`, `v01`, `s01-0001`. Texts `<name>: <introduction>`, the view without trailing `[sNN]`, and `<name>, <kind>, <date>: <title>` + blank line + passage. Metadata `type` is `intro`, `view` (with `sources`) or `source`.
- Key namespace `<namespace>-views` or `<namespace>-sources`; built before any path is used.
- Fetch: `[*fetch_command, url, out_path]`, fragment removed, `fetch_cwd`, one at a time, 120 s, no shell. Files `<stem>.txt` and `<stem>.refused.json` (`{"url", "exit_code"}`, `null` on timeout); `stem` = first 20 hex digits of SHA-256 of the URL.
- Every test docstring states `protects=…; fails_when=…; no_claim=…`. Made-up pages, local fetch script, no network.
- No change to `ProfileStore`, `HippoRAG.py`, existing tests or CI.

## Review Focus

- A URL with parentheses, a title with brackets, a kind with a comma, CRLF line ends: parsed exactly (criterion 1 test).
- Relative `sources_dir` in the config while the command runs in `fetch_cwd`: the text still lands in `sources_dir` (criterion 7 test).
- Two sources that differ only in `#fragment`: one fetch, also on retry (criterion 7 test).
- A fetch command that exits 0 but writes non-UTF-8: `load_page` raises `ValueError` naming the file (criterion 6 test).
- A mistyped citation such as `[s01,s02]` at the end of a view: an error, not view text (criterion 10 test).

## Decisions where the spec is silent

- A source line ends with `.`; that one period is not part of `date`.
- Headings are required in the order name, Introduction, Views, Sources. Views or Sources may be empty.
- A view that cites one source twice lists it once. Spaces between trailing codes are accepted.
- Pieces of a split long line pack with the lines after them like any other line.
- The temporary fetch folder is inside `sources_dir`, so the move is atomic.

---

### Task 1: Config and page parser (criteria 1, 9, 10)

**Files:** Create `src/hipporag/profiles/pages.py`, `tests/test_profiles_pages.py`.

**Interfaces:**
- Produces: the public names above; private `_parse_page(path: Path) -> tuple[str, str, list[tuple[str, str, list[str]]], dict[str, dict]]` (name, introduction, views as code/text/cited codes, sources by code).

- [ ] Write `test_sources_off_gives_the_intro_and_views_without_reading_sources`, `test_bad_config_and_slug_raise_validation_errors`, `test_malformed_pages_name_the_file_and_line`.
- [ ] Run `python -m unittest test_profiles_pages` from `tests/`; expect ImportError of `hipporag.profiles.pages`.
- [ ] Implement config, parser and the sources-off part of `load_page`. Run; expect pass.

### Task 2: Fetching (criteria 7, 8)

**Interfaces:**
- Produces: `fetch_sources`; private `_stem(url: str) -> str`, `_FETCH_TIMEOUT = 120`.

- [ ] Write `test_each_url_is_fetched_once_and_only_refused_ones_are_retried`, `test_failed_and_timed_out_commands_leave_no_text`.
- [ ] Run; expect failure in `fetch_sources` (not implemented).
- [ ] Implement with `subprocess.run` and a `TemporaryDirectory` under `sources_dir`. Run; expect pass.

### Task 3: Source documents (criteria 2, 3, 6; integration 4, 5)

**Interfaces:**
- Produces: private `_split(text: str, limit: int) -> list[str]`.

- [ ] Write `test_sources_on_keeps_the_views_and_adds_passages_of_every_source`, `test_passages_cover_the_saved_text_within_the_limit`, `test_missing_sources_raise_and_unusable_ones_are_reported`, `test_only_the_sources_index_returns_article_text`, `test_entity_in_a_view_and_an_article_is_one_node`. The integration tests use `World` from `test_profiles_store` with an OpenIE that returns known entity words.
- [ ] Run; expect each to fail because no source documents exist.
- [ ] Implement the splitter and source loading. Run; expect pass.

### Task 4: Exports, example, README, verification, PR

- [ ] Import the public names from `hipporag.profiles` in the tests; run; expect ImportError; add them to `__init__.py`.
- [ ] Add `examples/pov_pages.json` (the spec's example) and a README section, including the copyright warning.
- [ ] `python -m unittest discover -s tests`; commit (`Closes #6`), push, PR against `yuguang/HippoRAG`, enable auto-merge.
