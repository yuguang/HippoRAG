"""POV pages as ProfileStore documents, optionally with their sources' full text and the person's posts.

A page is ``<pages_dir>/<slug>.md``: ``# Name``, ``## Introduction``, ``## Views`` and ``## Sources``.
Article text is fetched by a configured command into ``sources_dir``. Posts are SocialCrawl rows in
``<posts_dir>/<slug>/<platform>.jsonl``. Loading a page only reads files.
"""
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from .model_config import ModelsConfig
from .models import Document, ProfileKey

_VIEW = re.compile(r"(v\d+)\. (.*?)((?:\s*\[s\d+\])*)")
_BROKEN_CITATION = re.compile(r"\[s\d[^\[\]]*\]?$")
_SOURCE = re.compile(r"(s\d+)\. \[(.+)\]\((\S+)\), (.+), ([^,]+)\.")
_HEADINGS = ("## Introduction", "## Views", "## Sources")
_FETCH_TIMEOUT = 120  # seconds per source
_LINK = re.compile(r"https?://\S+")
_REPOST = re.compile(r"RT[ :]")
_MIN_POST_CHARS = 80  # without links; shorter posts rarely state anything


class PagesConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pages_dir: Path
    sources_dir: Path
    namespace: str
    index_sources: StrictBool = False
    max_source_chars: Annotated[int, Field(ge=1)] | None = 200_000  # None = no cap
    chunk_chars: int = Field(default=1500, ge=200)
    fetch_command: list[str] = []
    fetch_cwd: Path | None = None
    index_posts: StrictBool = False
    posts_dir: Path | None = None
    max_posts: Annotated[int, Field(ge=1)] | None = 3000  # the newest ones; None = no cap
    models: ModelsConfig = ModelsConfig()

    @classmethod
    def load(cls, path: Path) -> "PagesConfig":
        """Reads a JSON config; its paths may use ``~`` and are relative to the file's folder."""
        path = Path(path)
        config = cls.model_validate_json(path.read_text(encoding="utf-8"))
        folder = path.absolute().parent
        resolved = {
            name: (folder / value.expanduser()).resolve()
            for name in ("pages_dir", "sources_dir", "fetch_cwd", "posts_dir")
            if (value := getattr(config, name)) is not None
        }
        return config.model_copy(update=resolved)

    def key(self, slug: str) -> ProfileKey:
        added = [name for name, on in (("sources", self.index_sources), ("posts", self.index_posts)) if on]
        setting = "-".join(added) or "views"
        return ProfileKey(namespace=f"{self.namespace}-{setting}", profile_id=slug)


class SkippedSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    url: str
    reason: Literal["refused", "too_long"]


class LoadedPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    documents: list[Document]
    skipped: list[SkippedSource]


def _parse_page(path: Path) -> tuple[str, str, list[tuple[str, str, list[str]]], dict[str, dict]]:
    """Returns the name, introduction, views as (code, text, cited codes) and sources by code."""
    # Split on newlines only: str.splitlines would also break a title at characters such as U+2028.
    lines = path.read_text(encoding="utf-8-sig").rstrip().split("\n")
    name = introduction = None
    views: list[tuple[int, str, str, list[str]]] = []
    sources: dict[str, dict] = {}
    view_codes: set[str] = set()
    section = 0  # how many of _HEADINGS have been passed
    number = 1

    def error(problem: str, line_number: int | None = None) -> ValueError:
        return ValueError(f"{path}:{line_number or number}: {problem}")

    for number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        if name is None:
            if not line.startswith("# "):
                raise error("expected '# Name'")
            name = line[2:].strip()
        elif section < len(_HEADINGS) and line == _HEADINGS[section]:
            if section == 1 and introduction is None:
                raise error("the introduction is missing")
            section += 1
        elif section == 1 and introduction is None and not line.startswith("#"):
            introduction = line
        elif section == 2:
            match = _VIEW.fullmatch(line)
            if not match or not match[2].strip() or _BROKEN_CITATION.search(match[2]):
                raise error("malformed view line")
            if match[1] in view_codes:
                raise error(f"repeated view code {match[1]}")
            view_codes.add(match[1])
            cited = list(dict.fromkeys(re.findall(r"s\d+", match[3])))
            views.append((number, match[1], match[2].strip(), cited))
        elif section == 3:
            match = _SOURCE.fullmatch(line)
            if not match:
                raise error("malformed source line")
            code, title, url, kind, date = match.groups()
            if code in sources:
                raise error(f"repeated source code {code}")
            sources[code] = {"code": code, "title": title, "url": url, "kind": kind, "date": date.strip()}
        else:
            expected = _HEADINGS[section] if section < len(_HEADINGS) else "a heading"
            raise error(f"expected '{expected}'")
    if section < len(_HEADINGS):
        raise error(f"the page ends before '{_HEADINGS[section]}'")
    for line_number, _, _, cited in views:
        for code in cited:
            if code not in sources:
                raise error(f"unknown source {code}", line_number)
    return name, introduction, [view[1:] for view in views], sources


def _without_fragment(url: str) -> str:
    return url.split("#", 1)[0]


def _stem(url: str) -> str:
    """File name for a URL, so that renumbered or shared sources are fetched once."""
    return hashlib.sha256(_without_fragment(url).encode("utf-8")).hexdigest()[:20]


def fetch_sources(config: PagesConfig, slug: str, retry_refused: bool = False) -> None:
    """Saves the text of each of the page's sources that is not yet saved or refused."""
    config.key(slug)  # rejects a slug that is unsafe in a path
    sources = _parse_page(config.pages_dir / f"{slug}.md")[3]
    if not config.fetch_command:
        raise ValueError("fetch_command is empty; set it in the config to fetch sources.")
    folder = config.sources_dir.resolve()  # the command runs in fetch_cwd, so it needs an absolute path
    folder.mkdir(parents=True, exist_ok=True)
    for url in dict.fromkeys(_without_fragment(source["url"]) for source in sources.values()):
        stem = _stem(url)
        text, refusal = folder / f"{stem}.txt", folder / f"{stem}.refused.json"
        if text.is_file() or (refusal.is_file() and not retry_refused):
            continue
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            output = Path(temporary) / "article.txt"
            try:
                exit_code = subprocess.run([*config.fetch_command, url, str(output)], cwd=config.fetch_cwd,
                                           timeout=_FETCH_TIMEOUT).returncode
            except subprocess.TimeoutExpired:
                exit_code = None
            if exit_code == 0 and output.is_file() and output.stat().st_size:
                os.replace(output, text)
                refusal.unlink(missing_ok=True)
            else:
                record = Path(temporary) / "refused.json"
                record.write_text(json.dumps({"url": url, "exit_code": exit_code}), encoding="utf-8")
                os.replace(record, refusal)


def _split(text: str, limit: int) -> list[str]:
    """Packs whole lines into passages of up to ``limit`` characters; longer lines are cut, at a space if any."""
    pieces = []
    for line in text.split("\n"):
        while len(line) > limit:
            cut = line.rfind(" ", 1, limit + 1)
            if cut < 0:
                cut = limit
            pieces.append(line[:cut])
            line = line[cut:].lstrip()
        pieces.append(line)
    passages, current = [], pieces[0]
    for piece in pieces[1:]:
        if len(current) + 1 + len(piece) <= limit:
            current = f"{current}\n{piece}"
        else:
            passages.append(current)
            current = piece
    passages.append(current)
    return [passage.strip() for passage in passages if passage.strip()]


def _source_documents(config: PagesConfig, name: str, sources: dict[str, dict]) -> LoadedPage:
    documents: list[Document] = []
    skipped: list[SkippedSource] = []
    missing: list[str] = []
    for code, source in sources.items():
        stem = _stem(source["url"])
        path = config.sources_dir / f"{stem}.txt"
        if not path.is_file():
            if (config.sources_dir / f"{stem}.refused.json").is_file():
                skipped.append(SkippedSource(code=code, url=source["url"], reason="refused"))
            else:
                missing.append(code)
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: the text of source {code} is not UTF-8 ({exc.reason}).") from exc
        if config.max_source_chars is not None and len(text) > config.max_source_chars:
            skipped.append(SkippedSource(code=code, url=source["url"], reason="too_long"))
            continue
        header = f"{name}, {source['kind']}, {source['date']}: {source['title']}"
        documents += [
            Document(id=f"{code}-{number:04d}", text=f"{header}\n\n{passage}",
                     metadata={"type": "source", **source})
            for number, passage in enumerate(_split(text, config.chunk_chars), start=1)
        ]
    if missing:
        raise FileNotFoundError(f"Sources never fetched: {', '.join(missing)}. Run fetch_sources first.")
    return LoadedPage(documents=documents, skipped=skipped)


def _read_posts(folder: Path) -> list[tuple[str, str, str, dict]]:
    """The person's own posts as (time, platform, text, post), newest first, each text once."""
    if not folder.is_dir():
        raise FileNotFoundError(f"No posts folder {folder}.")
    posts = []
    for path in sorted(folder.glob("*.jsonl")):
        with open(path, encoding="utf-8") as file:
            for number, line in enumerate(file, start=1):
                try:
                    post = json.loads(line)["post"]["post"]
                    text = (post["content"]["text"] or "").strip()
                    post["id"], post["url"]
                    published = post["published_at"]
                    own = (not _REPOST.match(text) and text[:1] not in ('"', "\u201c")
                           and len(_LINK.sub("", text).strip()) >= _MIN_POST_CHARS)
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    raise ValueError(f"{path}:{number}: not a post ({type(exc).__name__}: {exc})") from exc
                if own:
                    posts.append((published, path.stem, text, post))
    posts.sort(key=lambda row: row[:3], reverse=True)
    unique = {}
    for row in posts:  # a post shared on two platforms counts once
        unique.setdefault(" ".join(re.findall(r"\w+", _LINK.sub("", row[2]).casefold())), row)
    return list(unique.values())


def _post_documents(config: PagesConfig, name: str, slug: str) -> list[Document]:
    if config.posts_dir is None:
        raise ValueError("index_posts needs posts_dir; set it in the config.")
    documents = []
    for published, platform, text, post in _read_posts(config.posts_dir / slug)[:config.max_posts]:
        date = published[:10]
        passages = _split(text, config.chunk_chars)
        documents += [
            Document(id=f"{platform}-{post['id']}" + (f"-{number:04d}" if len(passages) > 1 else ""),
                     text=f"{name}, {platform} post, {date}:\n\n{passage}",
                     metadata={"type": "post", "platform": platform, "url": post["url"], "date": date})
            for number, passage in enumerate(passages, start=1)
        ]
    return documents


def load_page(config: PagesConfig, slug: str) -> LoadedPage:
    """The page's documents, from local files only."""
    config.key(slug)  # rejects a slug that is unsafe in a path
    name, introduction, views, sources = _parse_page(config.pages_dir / f"{slug}.md")
    documents = [Document(id="intro", text=f"{name}: {introduction}", metadata={"type": "intro"})]
    documents += [
        Document(id=code, text=text, metadata={"type": "view", "sources": [sources[c] for c in cited]})
        for code, text, cited in views
    ]
    skipped: list[SkippedSource] = []
    if config.index_sources:
        loaded = _source_documents(config, name, sources)
        documents, skipped = documents + loaded.documents, loaded.skipped
    if config.index_posts:
        documents += _post_documents(config, name, slug)
    return LoadedPage(documents=documents, skipped=skipped)
