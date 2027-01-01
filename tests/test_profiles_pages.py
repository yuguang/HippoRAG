import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pydantic import ValidationError
from test_profiles_store import World

from hipporag.profiles import PagesConfig, ProfileQA, ProfileStore, SkippedSource, fetch_sources, load_page, pages
from hipporag.utils.misc_utils import NerRawOutput, TripleRawOutput, compute_mdhash_id

VIEWS = [
    "v01. Deep work beats shallow work.[s01][s02]",
    "v02. Zorblat gardens reward patience.[s02]",
    "v03. Email should be batched [sic].",
]
SOURCES = [
    "s01. [On [Focus]](https://example.test/focus_(essay)), essay, long form, May 2024.",
    "s02. [Garden talk](https://example.test/garden), interview, 2023-01-02.",
]


def page(views=VIEWS, sources=SOURCES):
    return "\n".join(["# Ada Quill", "", "## Introduction", "Ada Quill writes about work.", "",
                      "## Views", "", *views, "", "## Sources", "", *sources, ""])


# Stands in for a real fetcher: what it does with a URL is read from articles.json beside it.
FETCH_SCRIPT = """
import json, sys, time
from pathlib import Path

url, out = sys.argv[1], Path(sys.argv[2])
here = Path(__file__).parent
with open(here / "calls.log", "a", encoding="utf-8") as log:
    log.write(url + "\\n")
behaviour = json.loads((here / "articles.json").read_text(encoding="utf-8"))[url]
if "text" in behaviour:
    out.write_bytes(behaviour["text"].encode(behaviour.get("encoding", "utf-8")))
else:
    out.write_text("partial " * behaviour.get("partial", 1), encoding="utf-8")
    time.sleep(behaviour.get("sleep", 0))
if behaviour.get("empty"):
    out.write_bytes(b"")
sys.exit(behaviour.get("exit", 0))
"""

FOCUS_URL = "https://example.test/focus_(essay)"
GARDEN_URL = "https://example.test/garden"


def stem(url):
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]


class PagesCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name).resolve()
        (self.tmp / "pages").mkdir()
        self.sources_dir = self.tmp / "sources"
        self.write_page(page())

    def write_page(self, text, slug="ada-quill"):
        (self.tmp / "pages" / f"{slug}.md").write_bytes(text.encode("utf-8"))

    def config(self, **fields):
        return PagesConfig(**{"pages_dir": self.tmp / "pages", "sources_dir": self.sources_dir,
                              "namespace": "wiki", **fields})

    def fetching_config(self, articles, **fields):
        """A config with sources on whose fetch_command serves ``articles``: URL -> behaviour."""
        scripts = self.tmp / "scripts"
        scripts.mkdir(exist_ok=True)
        (scripts / "fetch.py").write_text(FETCH_SCRIPT, encoding="utf-8")
        (scripts / "articles.json").write_text(json.dumps(articles), encoding="utf-8")
        return self.config(**{"index_sources": True, "fetch_command": [sys.executable, "fetch.py"],
                              "fetch_cwd": scripts, **fields})

    def calls(self):
        log = self.tmp / "scripts" / "calls.log"
        calls = log.read_text(encoding="utf-8").split() if log.exists() else []
        log.unlink(missing_ok=True)
        return calls

    def saved(self):
        return sorted(path.name for path in self.sources_dir.iterdir())


class LoadPageTest(PagesCase):
    def test_sources_off_gives_the_intro_and_views_without_reading_sources(self):
        """protects=the document ids, texts and metadata of a page with sources off;
        fails_when=a document is missing, extra or altered, a source code stays in a view, or anything
        under sources_dir is touched;
        no_claim=that real pages use no construct outside this one."""
        self.write_page(page().replace("\n", "\r\n").replace("v02.", "  v02."))
        real_stat, real_open = Path.stat, Path.open

        def guarded(real):
            def call(path, *args, **kwargs):
                if self.sources_dir == path or self.sources_dir in path.parents:
                    raise AssertionError(f"sources were read: {path}")
                return real(path, *args, **kwargs)
            return call

        with mock.patch.object(Path, "stat", guarded(real_stat)), mock.patch.object(Path, "open", guarded(real_open)):
            loaded = load_page(self.config(), "ada-quill")

        focus = {"code": "s01", "title": "On [Focus]", "url": "https://example.test/focus_(essay)",
                 "kind": "essay, long form", "date": "May 2024"}
        garden = {"code": "s02", "title": "Garden talk", "url": "https://example.test/garden",
                  "kind": "interview", "date": "2023-01-02"}
        self.assertEqual([(d.id, d.text, d.metadata) for d in loaded.documents], [
            ("intro", "Ada Quill: Ada Quill writes about work.", {"type": "intro"}),
            ("v01", "Deep work beats shallow work.", {"type": "view", "sources": [focus, garden]}),
            ("v02", "Zorblat gardens reward patience.", {"type": "view", "sources": [garden]}),
            ("v03", "Email should be batched [sic].", {"type": "view", "sources": []}),
        ])
        self.assertEqual(loaded.skipped, [])

    def test_bad_config_and_slug_raise_validation_errors(self):
        """protects=config typos, the switch type, paths relative to the config file and slugs used as paths;
        fails_when=an unknown field, a truthy non-boolean, a limit below its minimum or the slug ../x is
        accepted, or load resolves a path against the working directory;
        no_claim=that the configured folders exist."""
        path = self.tmp / "pages.json"
        base = {"pages_dir": "pages", "sources_dir": "~/pov", "namespace": "wiki"}

        def load(**fields):
            path.write_text(json.dumps({**base, **fields}), encoding="utf-8")
            return PagesConfig.load(path)

        config = load(fetch_cwd="scripts")
        self.assertEqual((config.pages_dir, config.sources_dir, config.fetch_cwd),
                         (self.tmp / "pages", (Path.home() / "pov").resolve(), self.tmp / "scripts"))
        self.assertEqual((config.index_sources, config.max_source_chars, config.chunk_chars, config.fetch_command),
                         (False, 200_000, 1500, []))
        self.assertIsNone(load(max_source_chars=None).max_source_chars)
        self.assertEqual(config.key("ada-quill").namespace, "wiki-views")
        self.assertEqual(load(index_sources=True).key("ada-quill").namespace, "wiki-sources")
        for bad in ({"index_source": True}, {"index_sources": "true"}, {"index_sources": 1},
                    {"max_source_chars": 0}, {"chunk_chars": 199}):
            with self.assertRaises(ValidationError, msg=bad):
                load(**bad)
        (self.tmp / "x.md").write_text(page(), encoding="utf-8")
        for index_sources in (False, True):
            unsafe = self.config(index_sources=index_sources, fetch_command=["never-started"])
            for call in (load_page, fetch_sources):
                with self.assertRaises(ValidationError):
                    call(unsafe, "../x")
        self.assertFalse(self.sources_dir.exists())

    def test_malformed_pages_name_the_file_and_line(self):
        """protects=against silently loading a broken page;
        fails_when=a broken line, repeated code or unknown citation is accepted or reported without its
        file and line number;
        no_claim=that every possible malformation is detected."""
        lines = page().split("\n")
        view, source = lines.index(VIEWS[1]) + 1, lines.index(SOURCES[1]) + 1
        cases = [
            (view, "v02 No period after the code.[s01]"),
            (view, "v02. [s01]"),
            (view, "Zorblat gardens reward patience."),
            (view, "v02. Mistyped citation.[s01,s02]"),
            (view, "v02. Unclosed citation.[s01"),
            (view, "v01. Repeated view code."),
            (view, "v02. Unknown source.[s09]"),
            (source, "s02. Garden talk, interview, 2023."),
            (source, "s02. [Garden talk](https://example.test/garden), 2023."),
            (source, "s02. [Garden talk](https://example.test/garden), interview, 2023"),
            (source, "s01. [Again](https://example.test/again), essay, 2020."),
            (1, "Ada Quill"),
            (lines.index("## Views") + 1, "A second introduction line."),
        ]
        for number, broken in cases:
            changed = list(lines)
            changed[number - 1] = broken
            self.write_page("\n".join(changed))
            with self.assertRaises(ValueError, msg=broken) as caught:
                load_page(self.config(), "ada-quill")
            self.assertIn(f"ada-quill.md:{number}:", str(caught.exception), broken)
        self.write_page("\n".join(lines[:lines.index("## Sources")]))
        with self.assertRaisesRegex(ValueError, r"ada-quill\.md:\d+:"):
            load_page(self.config(), "ada-quill")


class FetchSourcesTest(PagesCase):
    def test_each_url_is_fetched_once_and_only_refused_ones_are_retried(self):
        """protects=against repeated fetching, keyed by URL without fragment, and retrying refusals;
        fails_when=a saved or refused URL runs again, renumbered or shared sources run twice, a retry runs
        a saved URL, or a relative sources_dir is resolved against fetch_cwd;
        no_claim=anything about real sites or concurrent callers."""
        sources = [f"s01. [Focus]({FOCUS_URL}#part-one), essay, 2024.",
                   f"s02. [Garden]({GARDEN_URL}), interview, 2023.",
                   f"s03. [Focus again]({FOCUS_URL}#part-two), essay, 2024."]
        self.write_page(page(sources=sources))
        articles = {FOCUS_URL: {"text": "Focus article."}, GARDEN_URL: {"exit": 3}}
        self.fetching_config(articles)
        (self.tmp / "pages.json").write_text(json.dumps({
            "pages_dir": "pages", "sources_dir": "sources", "namespace": "wiki", "index_sources": True,
            "fetch_command": [sys.executable, "fetch.py"], "fetch_cwd": "scripts"}), encoding="utf-8")
        config = PagesConfig.load(self.tmp / "pages.json")

        fetch_sources(config, "ada-quill")
        self.assertEqual(self.calls(), [FOCUS_URL, GARDEN_URL])
        self.assertEqual(self.saved(), sorted([f"{stem(FOCUS_URL)}.txt", f"{stem(GARDEN_URL)}.refused.json"]))
        refusal = self.sources_dir / f"{stem(GARDEN_URL)}.refused.json"
        self.assertEqual(json.loads(refusal.read_text()), {"url": GARDEN_URL, "exit_code": 3})

        self.write_page(page(sources=[line.replace("s01.", "s04.") for line in sources] + [
            f"s01. [Moved]({FOCUS_URL}), essay, 2024."]), slug="bo-vale")
        for slug in ("ada-quill", "bo-vale"):
            fetch_sources(config, slug)
        self.assertEqual(self.calls(), [])

        fetch_sources(config, "ada-quill", retry_refused=True)
        self.assertEqual(self.calls(), [GARDEN_URL])
        self.fetching_config({**articles, GARDEN_URL: {"text": "Garden article."}})
        fetch_sources(config, "ada-quill", retry_refused=True)
        self.assertEqual(self.calls(), [GARDEN_URL])
        self.assertEqual(self.saved(), sorted([f"{stem(FOCUS_URL)}.txt", f"{stem(GARDEN_URL)}.txt"]))

    def test_failed_and_timed_out_commands_leave_no_text(self):
        """protects=against indexing a partial or empty download, and the refusal record;
        fails_when=a non-zero exit, an empty or missing output or a timeout leaves a .txt file or a wrong
        record, or a command that cannot start records a refusal;
        no_claim=that a timeout also stops processes the command started."""
        config = self.fetching_config({FOCUS_URL: {"exit": 1}, GARDEN_URL: {"sleep": 60}})
        with mock.patch.object(pages, "_FETCH_TIMEOUT", 3):
            fetch_sources(config, "ada-quill")
        records = {path.name: json.loads(path.read_text()) for path in self.sources_dir.iterdir()}
        self.assertEqual(records, {
            f"{stem(FOCUS_URL)}.refused.json": {"url": FOCUS_URL, "exit_code": 1},
            f"{stem(GARDEN_URL)}.refused.json": {"url": GARDEN_URL, "exit_code": None},
        })
        config = self.fetching_config({FOCUS_URL: {"empty": True}, GARDEN_URL: {"empty": True}})
        fetch_sources(config, "ada-quill", retry_refused=True)
        self.assertEqual([name for name in self.saved() if name.endswith(".txt")], [])
        self.assertEqual(json.loads((self.sources_dir / f"{stem(GARDEN_URL)}.refused.json").read_text())["exit_code"], 0)

        for path in self.sources_dir.iterdir():
            path.unlink()
        with self.assertRaises(FileNotFoundError):
            fetch_sources(self.fetching_config({}, fetch_command=[str(self.tmp / "no-such-command")]), "ada-quill")
        with self.assertRaisesRegex(ValueError, "fetch_command"):
            fetch_sources(self.fetching_config({}, fetch_command=[]), "ada-quill")
        self.assertEqual(self.saved(), [])


class SourceDocumentsTest(PagesCase):
    def test_sources_on_keeps_the_views_and_adds_passages_of_every_source(self):
        """protects=the comparison between the two settings, and source ids, header and metadata;
        fails_when=an intro or view document differs with sources on, a saved source adds no passage, or a
        source document is mislabelled;
        no_claim=that the header helps extraction."""
        self.write_page(page(sources=[SOURCES[0].replace("(essay))", "(essay)#notes)"), SOURCES[1]]))
        config = self.fetching_config({FOCUS_URL: {"text": "I like long walks.\n"},
                                       GARDEN_URL: {"text": "I grow beans."}})
        fetch_sources(config, "ada-quill")
        loaded = load_page(config, "ada-quill")
        off = load_page(self.config(), "ada-quill")

        self.assertEqual(loaded.documents[:4], off.documents)
        self.assertEqual([(d.id, d.text) for d in loaded.documents[4:]], [
            ("s01-0001", "Ada Quill, essay, long form, May 2024: On [Focus]\n\nI like long walks."),
            ("s02-0001", "Ada Quill, interview, 2023-01-02: Garden talk\n\nI grow beans."),
        ])
        self.assertEqual(loaded.documents[4].metadata, {
            "type": "source", "code": "s01", "title": "On [Focus]", "url": f"{FOCUS_URL}#notes",
            "kind": "essay, long form", "date": "May 2024"})
        self.assertEqual(loaded.skipped, [])

    def test_passages_cover_the_saved_text_within_the_limit(self):
        """protects=all article text reaching the index in bounded passages;
        fails_when=text is lost, repeated or reordered, a passage exceeds chunk_chars, lines that fit are not
        packed, or a long line is not cut at a space where it has one;
        no_claim=that passage boundaries are good for retrieval."""
        words = " ".join(f"word{i}" for i in range(120))
        article = "\n".join(["First short line.", "Second short line.", "", words, "x" * 450, "   ",
                             "y" * 200, "", "Caf\u00e9 is the last line."])
        config = self.fetching_config({FOCUS_URL: {"text": article}, GARDEN_URL: {"text": "  \n \n"}},
                                      chunk_chars=200)
        fetch_sources(config, "ada-quill")
        documents = load_page(config, "ada-quill").documents[4:]

        self.assertEqual([d.id for d in documents], [f"s01-{i:04d}" for i in range(1, len(documents) + 1)])
        passages = [d.text.split("\n\n", 1)[1] for d in documents]
        self.assertEqual("".join("".join(passages).split()), "".join(article.split()))
        self.assertEqual([p for p in passages if len(p) > 200 or not p.strip()], [])
        self.assertTrue(passages[0].startswith("First short line.\nSecond short line."))
        self.assertIn("x" * 200, passages)
        self.assertIn("y" * 200, passages)
        cut_words = [w for p in passages for w in p.split() if w.startswith("word")]
        self.assertEqual(cut_words, words.split())

    def test_missing_sources_raise_and_unusable_ones_are_reported(self):
        """protects=against an index that silently lacks sources;
        fails_when=a never-fetched source is ignored, a refused or over-long one is loaded or unreported, a
        text of exactly the cap is skipped, or no cap still skips;
        no_claim=that a saved text is the whole article."""
        third = "https://example.test/third"
        self.write_page(page(sources=[*SOURCES, f"s03. [Third]({third}), talk, 2022."]))
        config = self.fetching_config({FOCUS_URL: {"text": "a" * 300}, GARDEN_URL: {"exit": 2},
                                       third: {"text": "b" * 301}}, max_source_chars=300)
        with self.assertRaisesRegex(FileNotFoundError, "s01, s02, s03"):
            load_page(config, "ada-quill")
        fetch_sources(config, "ada-quill")
        with mock.patch.object(pages.subprocess, "run", side_effect=AssertionError("load_page fetched")):
            loaded = load_page(config, "ada-quill")
        self.assertEqual(loaded.skipped, [SkippedSource(code="s02", url=GARDEN_URL, reason="refused"),
                                          SkippedSource(code="s03", url=third, reason="too_long")])
        self.assertEqual({d.id[:3] for d in loaded.documents[4:]}, {"s01"})
        uncapped = load_page(config.model_copy(update={"max_source_chars": None}), "ada-quill")
        self.assertEqual({d.id[:3] for d in uncapped.documents[4:]}, {"s01", "s03"})

        (self.sources_dir / f"{stem(third)}.txt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "s03") as caught:
            load_page(config, "ada-quill")
        self.assertNotIn("s01", str(caught.exception))
        (self.sources_dir / f"{stem(third)}.txt").write_bytes("caf\u00e9".encode("latin-1"))
        with self.assertRaisesRegex(ValueError, f"{stem(third)}.txt"):
            load_page(config, "ada-quill")


class PostDocumentsTest(PagesCase):
    OWN = "I think every garden should be open to every neighbour, and I will keep saying so until it is true."

    def post(self, number, text, day, **fields):
        return {"post": {"post": {"id": str(number), "url": f"https://social.test/{number}",
                                  "content": {"text": text}, "published_at": f"2026-05-{day:02d}T10:00:00.000Z",
                                  **fields}}}

    def write_posts(self, platform, rows, slug="ada-quill"):
        folder = self.tmp / "posts" / slug
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{platform}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def load(self, **fields):
        config = self.config(index_posts=True, posts_dir=self.tmp / "posts", **fields)
        return load_page(config, "ada-quill").documents[4:]

    def test_a_post_becomes_a_labelled_document_after_the_views(self):
        """protects=the id, header, text and metadata of a post, and the views beside it;
        fails_when=a view differs with posts on, or a post lacks its platform, date or link;
        no_claim=that posts improve any answer."""
        self.write_posts("truthsocial", [self.post(7, f"  {self.OWN}\n", 3)])
        config = self.config(index_posts=True, posts_dir=self.tmp / "posts")
        documents = load_page(config, "ada-quill").documents
        self.assertEqual(documents[:4], load_page(self.config(), "ada-quill").documents)
        self.assertEqual([(d.id, d.text) for d in documents[4:]], [
            ("truthsocial-7", f"Ada Quill, truthsocial post, 2026-05-03:\n\n{self.OWN}")])
        self.assertEqual(documents[4].metadata, {
            "type": "post", "platform": "truthsocial", "url": "https://social.test/7", "date": "2026-05-03"})

    def test_only_the_persons_own_longer_posts_are_kept(self):
        """protects=against reposts, quotations, near-empty and repeated posts;
        fails_when=one of them is indexed, links count towards the length, or a post that only mentions RT or
        quotes later on is dropped;
        no_claim=that every remaining post is the person's own wording."""
        link = "https://news.test/" + "a-long-headline-" * 8
        kept = [self.OWN, f"{self.OWN} RT if you agree.", f'{self.OWN} As they say, "grow".']
        dropped = [f"RT @ben: {self.OWN}", f"RT: {link}{self.OWN}", f'"{self.OWN}"', f"\u201c{self.OWN}\u201d",
                   "Too short.", f"Short headline: {link}", link, None, f"{self.OWN.upper()}  {link}"]
        self.write_posts("truthsocial", [self.post(n, t, 20 - n) for n, t in enumerate(kept + dropped)])
        self.write_posts("facebook", [self.post(90, self.OWN, 1)])
        self.assertEqual([d.id for d in self.load()], ["truthsocial-0", "truthsocial-1", "truthsocial-2"])

    def test_the_newest_posts_over_all_platforms_are_kept(self):
        """protects=which posts survive the cap;
        fails_when=an older post displaces a newer one, or the cap counts per platform or counts passages;
        no_claim=that recent posts are the most useful."""
        self.write_posts("truthsocial", [self.post(n, f"{self.OWN} Number {n}.", n) for n in (1, 5, 3)])
        self.write_posts("facebook", [self.post(4, f"{self.OWN} " + "Number four. " * 30, 4)])
        found = [d.id for d in self.load(max_posts=2, chunk_chars=200)]
        self.assertEqual(found[0], "truthsocial-5")
        self.assertEqual(found[1:], [f"facebook-4-{n:04d}" for n in range(1, len(found))])
        self.assertGreater(len(found), 2)
        self.assertEqual(len(self.load(max_posts=None)), 4)

    def test_missing_or_malformed_posts_raise(self):
        """protects=against an index that silently lacks posts;
        fails_when=an unset or absent folder or an unreadable line loads as no posts;
        no_claim=that the collection itself is complete."""
        with self.assertRaisesRegex(ValueError, "posts_dir"):
            load_page(self.config(index_posts=True), "ada-quill")
        with self.assertRaisesRegex(FileNotFoundError, "ada-quill"):
            self.load()
        self.write_posts("truthsocial", [self.post(1, self.OWN, 1), {"post": {"id": "2"}}])
        with self.assertRaisesRegex(ValueError, r"truthsocial\.jsonl:2"):
            self.load()

    def test_each_setting_has_its_own_index(self):
        """protects=existing indexes when posts are turned on;
        fails_when=two settings share a key or an old key changes;
        no_claim=nothing about the indexes' content."""
        keys = [self.config(index_sources=s, index_posts=p).key("ada-quill").namespace
                for s, p in ((False, False), (True, False), (False, True), (True, True))]
        self.assertEqual(keys, ["wiki-views", "wiki-sources", "wiki-posts", "wiki-sources-posts"])


class EntityOpenIE:
    """One (person, mentions, entity) triple for each made-up entity named in a passage."""

    def batch_openie(self, rows):
        ner, triples = {}, {}
        for chunk_id, row in rows.items():
            found = [name for name in ("Zorblat", "Quillon") if name in row["content"]] or ["work"]
            ner[chunk_id] = NerRawOutput(chunk_id, "", ["Ada Quill", *found], {})
            triples[chunk_id] = TripleRawOutput(chunk_id, "", [["Ada Quill", "mentions", n] for n in found], {})
        return ner, triples


class SyncedPageTest(PagesCase):
    """A real ProfileStore with fake models, holding one page under both settings."""

    ARTICLE = "In Zorblat gardens I met Quillon."

    def setUp(self):
        super().setUp()
        world = World()

        def factory(path):
            rag = world.factory(path)
            rag.openie = EntityOpenIE()
            return rag

        self.store = ProfileStore(self.tmp / "root", factory)
        self.addCleanup(self.store.close)
        sources_on = self.fetching_config({FOCUS_URL: {"text": "Nothing of note."},
                                           GARDEN_URL: {"text": self.ARTICLE}})
        fetch_sources(sources_on, "ada-quill")
        self.keys = {}
        for name, config in (("views", self.config()), ("sources", sources_on)):
            self.keys[name] = config.key("ada-quill")
            self.store.sync(self.keys[name], load_page(config, "ada-quill").documents)

    def test_only_the_sources_index_returns_article_text(self):
        """protects=both settings living side by side in one store;
        fails_when=a key is not ready, one sync replaces the other index, or article text is in the views
        index or missing from the sources index;
        no_claim=that article text improves any answer."""
        found = {}
        for name, profile in self.keys.items():
            self.assertEqual(self.store.status(profile).state, "ready")
            evidence = ProfileQA(self.store).evidence(profile, "Who did Ada meet in the garden?", top_k=50)
            found[name] = [p.ids for p in evidence.passages if "Quillon" in p.text]
        self.assertEqual(found, {"views": [], "sources": [["s02-0001"]]})

    def test_entity_in_a_view_and_an_article_is_one_node(self):
        """protects=the graph link between views and articles;
        fails_when=a shared entity gets two nodes or is not connected to both passages;
        no_claim=that real extraction names the entity the same way in both."""
        documents = {d.id: d for d in load_page(self.config(index_sources=True), "ada-quill").documents}
        passages = {compute_mdhash_id(documents[i].text, prefix="chunk-") for i in ("v02", "s02-0001")}
        with self.store.open(self.keys["sources"]) as (rag, _):
            nodes = [vertex for vertex in rag.graph.vs if vertex["content"] == "zorblat"]
            self.assertEqual(len(nodes), 1)
            neighbours = {rag.graph.vs[i]["name"] for i in rag.graph.neighbors(nodes[0].index, mode="all")}
        self.assertLessEqual(passages, neighbours)


if __name__ == "__main__":
    unittest.main()
