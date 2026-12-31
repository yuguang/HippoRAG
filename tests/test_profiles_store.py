import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from pydantic import ValidationError

import hipporag
from hipporag.HippoRAG import HippoRAG
from hipporag.llm.openai_gpt import CacheOpenAI
from hipporag.profiles import Document, ProfileBusy, ProfileKey, ProfileNotIndexed, ProfileQA, ProfileStore
from hipporag.utils.config_utils import BaseConfig
from hipporag.utils.misc_utils import NerRawOutput, TripleRawOutput

SRC = str(Path(hipporag.__file__).resolve().parents[1])
TIMEOUT = 30


def key(profile_id, namespace="bench"):
    return ProfileKey(namespace=namespace, profile_id=profile_id)


def docs(**texts):
    return [Document(id=doc_id, text=text) for doc_id, text in texts.items()]


class World:
    """Fake models shared by every instance a factory builds, with counters and fault switches."""

    def __init__(self):
        self.embedding_name = "fake-embedding"
        self.llm_calls = 0
        self.encoded = []
        self.extracted = []
        self.answer = "mocked answer"
        self.prompts = []
        self.rerank_error = False
        self.fail_on = None
        self.gate = None
        self.entered = threading.Event()
        self.qa_llm_factory = None
        self.live = set()
        self.max_live = 0
        self.problems = []
        self._lock = threading.Lock()

    def block_extraction(self):
        self.gate = threading.Event()
        self.entered.clear()

    def factory(self, path, embedding_name=None):
        world = self
        name = embedding_name or self.embedding_name
        config = BaseConfig(save_dir=str(path), llm_name="fake-llm", embedding_model_name=name, save_openie=True)
        qa_llm = self.qa_llm_factory(config) if self.qa_llm_factory else FakeLLM(self)
        rag = HippoRAG(
            global_config=config,
            extraction_llm=FakeLLM(self),
            qa_llm=qa_llm,
            embedding_model=FakeEmbeddingModel(self, dimensions=16 if name == "fake-embedding" else 24),
            index_identity="fake-components-v1",
        )
        rag.openie = FakeOpenIE(self)
        retrieve, close = rag.retrieve, rag.close

        def checked_retrieve(*args, **kwargs):
            if rag not in world.live:
                world.problems.append("queried a closed instance")
            result = retrieve(*args, **kwargs)
            if rag not in world.live:
                world.problems.append("closed while in use")
            return result

        def tracked_close():
            with world._lock:
                world.live.discard(rag)
            close()

        rag.retrieve, rag.close = checked_retrieve, tracked_close
        with self._lock:
            self.live.add(rag)
            self.max_live = max(self.max_live, len(self.live))
        return rag


class FakeLLM:
    def __init__(self, world):
        self.world = world

    def infer(self, messages, **kwargs):
        self.world.llm_calls += 1
        content = messages[-1]["content"]
        if "fact_before_filter" in content:
            if self.world.rerank_error:
                raise RuntimeError("rerank is down")
            facts = content.split("[[ ## fact_before_filter ## ]]\n", 1)[1].split("\n\n", 1)[0]
            return f"[[ ## fact_after_filter ## ]]\n{facts}\n\n[[ ## completed ## ]]", {}, False
        self.world.prompts.append(messages)
        return self.world.answer, {}, False


class FakeEmbeddingModel:
    def __init__(self, world, dimensions):
        self.world = world
        self.dimensions = dimensions

    def batch_encode(self, texts, **kwargs):
        texts = [texts] if isinstance(texts, str) else list(texts)
        self.world.encoded.extend(texts)
        rows = []
        for text in texts:
            vector = np.full(self.dimensions, 0.01, dtype=np.float32)
            for word in text.lower().split():
                vector[int(hashlib.md5(word.strip(".?!,").encode()).hexdigest(), 16) % self.dimensions] += 1
            rows.append(vector / np.linalg.norm(vector))
        return np.asarray(rows)


class FakeOpenIE:
    """One triple per passage: first word, second word, the rest."""

    def __init__(self, world):
        self.world = world

    def batch_openie(self, rows):
        ner, triples = {}, {}
        for chunk_id, row in rows.items():
            text = row["content"]
            if self.world.gate is not None:
                self.world.entered.set()
                if not self.world.gate.wait(TIMEOUT):
                    raise RuntimeError("test gate was never released")
            if self.world.fail_on and self.world.fail_on in text:
                raise RuntimeError(f"extraction failed on: {text}")
            self.world.extracted.append(text)
            words = text.rstrip(".").split()
            triple = [words[0], words[1], " ".join(words[2:])]
            usage = {"prompt_tokens": 10, "completion_tokens": 2}
            ner[chunk_id] = NerRawOutput(chunk_id, "", [triple[0], triple[2]], dict(usage))
            triples[chunk_id] = TripleRawOutput(chunk_id, "", [triple], dict(usage))
        return ner, triples


class StoreCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "root"
        self.world = World()

    def make_store(self, max_open=4, factory=None):
        store = ProfileStore(self.root, factory or self.world.factory, max_open=max_open)
        self.addCleanup(store.close)
        return store

    def files(self):
        return [path for path in self.root.rglob("*") if path.is_file()]

    def in_thread(self, target):
        """Runs target on a daemon thread; the returned function joins it with a time limit."""
        outcome = {}

        def run():
            try:
                outcome["value"] = target()
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        def join():
            thread.join(TIMEOUT)
            self.assertFalse(thread.is_alive(), "thread did not finish")
            if "error" in outcome:
                raise outcome["error"]
            return outcome.get("value")

        return join


class ProfileStoreTest(StoreCase):
    def test_profiles_never_return_each_others_passages(self):
        """protects=isolation between profiles, including one profile_id in two namespaces;
        fails_when=a query returns a passage synced to another profile;
        no_claim=anything about ranking quality with real models."""
        qa = ProfileQA(self.make_store())
        texts = {
            key("alice"): "Alice likes tennis.",
            key("bob"): "Bob likes chess.",
            key("alice", "other"): "Carol likes opera.",
        }
        for profile, text in texts.items():
            self.assertEqual(qa.store.sync(profile, docs(d1=text)).state, "ready")
        for profile, text in texts.items():
            evidence = qa.evidence(profile, "Who likes what?")
            self.assertEqual([passage.text for passage in evidence.passages], [text])

    def test_invalid_key_raises_and_creates_nothing(self):
        """protects=the store root against path traversal through keys;
        fails_when=a key outside the pattern is accepted or anything is written for it;
        no_claim=protection for callers that bypass validation with model_construct."""
        self.make_store()
        for bad in ("../x", "x/y", "..", ".lock", "", "-a", "A", "x\n", "a" * 81):
            with self.assertRaises(ValidationError, msg=repr(bad)):
                ProfileKey(namespace=bad, profile_id="p")
            with self.assertRaises(ValidationError, msg=repr(bad)):
                ProfileKey(namespace="n", profile_id=bad)
        self.assertEqual([path.name for path in self.root.iterdir()], [".lock"])
        self.assertEqual([path.name for path in self.root.parent.iterdir()], ["root"])
        ProfileKey(namespace="a" * 80, profile_id="0_-a")

    def test_syncing_an_unchanged_set_makes_no_model_calls(self):
        """protects=cost of a repeated sync, also after a restart and in another order;
        fails_when=an unchanged set reaches the LLM or embedding model or bumps the version;
        no_claim=that constructing a real embedding model is free."""
        store = self.make_store()
        documents = docs(a="Alice likes tennis.", b="Alice owns a canoe.")
        first = store.sync(key("p"), documents)
        calls = (self.world.llm_calls, len(self.world.encoded), len(self.world.extracted))
        self.assertEqual(store.sync(key("p"), documents[::-1]), first)
        store.close()
        restarted = self.make_store()
        self.assertEqual(restarted.sync(key("p"), documents), first)
        self.assertEqual((self.world.llm_calls, len(self.world.encoded), len(self.world.extracted)), calls)
        self.assertEqual((first.version, first.documents), (1, 2))
        self.assertEqual(sorted(path.name for path in (self.root / "bench" / "p").iterdir()), ["current.json", "v1"])
        with self.assertRaisesRegex(ValueError, "unique"):
            restarted.sync(key("p"), [Document(id="a", text="one"), Document(id="a", text="two")])

    def test_adding_one_document_extracts_only_that_document(self):
        """protects=incremental indexing and the reported LLM use of the last build;
        fails_when=kept documents are extracted again or usage counts them;
        no_claim=the number of requests a real OpenIE makes."""
        store = self.make_store()
        kept = {"a": "Alice likes tennis.", "b": "Alice owns a canoe."}
        store.sync(key("p"), docs(**kept))
        self.world.extracted.clear()
        status = store.sync(key("p"), docs(**kept, c="Alice visits Lisbon."))
        self.assertEqual(self.world.extracted, ["Alice visits Lisbon."])
        self.assertEqual((status.version, status.documents), (2, 3))
        self.assertEqual(status.usage.model_dump(), {"llm_calls": 2, "prompt_tokens": 20, "completion_tokens": 4})
        self.assertEqual(store.status(key("p")), status)

    def test_removed_text_leaves_no_file_containing_it(self):
        """protects=deletion of removed text from stores, graph, OpenIE JSON, LLM cache and error records;
        fails_when=any file under the profile folder still holds the removed text or its entity, or an
        empty set leaves the folder behind;
        no_claim=erasure from disk blocks, backups or logs, or facts that another document repeats."""
        secret = "Quokkaville"

        def cached_llm(config):
            llm = CacheOpenAI.from_experiment_config(config)
            response = mock.Mock(choices=[mock.Mock(finish_reason="stop")], usage=mock.Mock(
                prompt_tokens=1, completion_tokens=1, total_tokens=2, prompt_tokens_details=None,
                completion_tokens_details=None), id=None, model=None, _request_id=None)
            response.choices[0].message.content = f"They live in {secret}."
            llm.openai_client = mock.Mock()
            llm.openai_client.chat.completions.create.return_value = response
            return llm

        self.world.qa_llm_factory = cached_llm
        patcher = mock.patch.dict(os.environ, {"OPENAI_API_KEY": "not-a-real-key"})
        patcher.start()
        self.addCleanup(patcher.stop)
        store = self.make_store()
        folder = self.root / "bench" / "p"
        kept = "Alice likes tennis."

        def holders():
            needle = secret.lower().encode()
            found = [p for p in folder.rglob("*") if p.is_file() and needle in p.read_bytes().lower()]
            for path in folder.rglob("*.parquet"):
                if secret.lower() in pd.read_parquet(path)[["hash_id", "content"]].to_csv().lower():
                    found.append(path)
            return found

        store.sync(key("p"), docs(a=kept, b=f"Alice visited {secret}."))
        ProfileQA(store).ask(key("p"), f"Where did they go, {secret}?")
        before = {path.name for path in holders()}
        self.assertTrue({"fake-llm_cache.sqlite", "graph.pickle", "vdb_chunk.parquet",
                         "openie_results_ner_fake-llm.json"} <= before, before)

        self.world.fail_on = "Bhutan"
        self.assertEqual(store.sync(key("p"), docs(a=kept, c=f"Bhutan borders {secret}.")).state, "failed")
        self.world.fail_on = None
        status = store.sync(key("p"), docs(a=kept))
        self.assertEqual((status.state, status.version), ("ready", 2))
        self.assertEqual(holders(), [])
        self.assertEqual([path for path in folder.rglob("llm_cache")], [])
        evidence = ProfileQA(store).evidence(key("p"), "Where did Alice go?")
        self.assertEqual([passage.text for passage in evidence.passages], [kept])

        self.assertEqual(store.sync(key("p"), []).state, "missing")
        self.assertFalse(folder.exists())

    def test_failed_build_keeps_the_previous_version(self):
        """protects=availability and the failure record across a restart, and cleanup of partial versions;
        fails_when=a build error loses the old index, is forgotten after restart or leaves a partial folder;
        no_claim=recovery from a disk that fails during the swap."""
        store = self.make_store()
        qa = ProfileQA(store)
        store.sync(key("p"), docs(a="Alice likes tennis."))
        self.world.fail_on = "Lisbon"
        changed = docs(a="Alice likes tennis.", b="Alice visits Lisbon.")
        status = store.sync(key("p"), changed)

        self.assertEqual((status.state, status.version, status.documents), ("failed", 1, 1))
        self.assertIn("extraction failed", status.error)
        self.assertEqual(store.status(key("p")), status)
        evidence = qa.evidence(key("p"), "What does Alice like?")
        self.assertEqual((evidence.version, [p.text for p in evidence.passages]), (1, ["Alice likes tennis."]))
        folder = self.root / "bench" / "p"
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["current.json", "status.json", "v1"])

        store.close()
        (folder / "v7").mkdir()
        restarted = self.make_store()
        self.assertEqual(restarted.status(key("p")), status)
        self.assertFalse((folder / "v7").exists())
        self.world.fail_on = None
        recovered = restarted.sync(key("p"), changed)
        self.assertEqual((recovered.state, recovered.version, recovered.error), ("ready", 2, None))
        self.assertFalse((folder / "status.json").exists())

        self.world.fail_on = "Oslo"
        first_build = restarted.sync(key("new"), docs(a="Bob visits Oslo."))
        self.assertEqual((first_build.state, first_build.version), ("failed", None))
        with self.assertRaises(ProfileNotIndexed):
            ProfileQA(restarted).evidence(key("new"), "Where?")

    def test_eight_threads_over_six_profiles_with_two_slots(self):
        """protects=correct results and the max_open bound under contention for slots;
        fails_when=a thread errors, hangs, sees another profile, uses a closed instance or more than two
        instances are loaded;
        no_claim=absence of every race; this samples some interleavings."""
        store = self.make_store(max_open=2)
        qa = ProfileQA(store)
        texts = {key(f"p{i}"): f"Person{i} likes hobby{i}." for i in range(6)}
        for profile, text in texts.items():
            store.sync(profile, docs(d=text))
        self.assertEqual(self.world.live, set())
        self.world.max_live = 0
        profiles = list(texts)
        results = []

        def work(offset):
            for step in range(8):
                profile = profiles[(offset + step * (offset % 3 + 1)) % len(profiles)]
                evidence = qa.evidence(profile, "What is liked?")
                results.append((texts[profile], [p.text for p in evidence.passages]))

        for join in [self.in_thread(lambda offset=offset: work(offset)) for offset in range(8)]:
            join()
        self.assertEqual(len(results), 64)
        self.assertEqual([item for item in results if item[1] != [item[0]]], [])
        self.assertEqual(self.world.problems, [])
        self.assertLessEqual(self.world.max_live, 2)
        store.close()
        self.assertEqual(self.world.live, set())

    def test_second_process_on_the_same_root_fails(self):
        """protects=single ownership of a root across processes;
        fails_when=another process can open a root that is in use, or cannot after close;
        no_claim=network filesystems without working file locks."""
        store = self.make_store()
        script = (
            "import sys; from pathlib import Path; from hipporag.profiles import ProfileStore\n"
            "ProfileStore(Path(sys.argv[1]), lambda path: None).close()\n"
        )

        def second_process():
            return subprocess.run(
                [sys.executable, "-c", script, str(self.root)], capture_output=True, text=True,
                timeout=120, env={**os.environ, "PYTHONPATH": SRC},
            )

        refused = second_process()
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("already in use by another ProfileStore", refused.stderr)
        store.close()
        allowed = second_process()
        self.assertEqual(allowed.returncode, 0, allowed.stderr)

    def test_changed_embedding_model_rebuilds_while_the_old_version_answers(self):
        """protects=full rebuild on a model change, queries during a build and ProfileBusy;
        fails_when=old vectors are reused, a query blocks or sees the partial build, a second writer gets
        in, close does not wait, or a restart silently searches an empty index;
        no_claim=that a factory unable to build the old models can serve the old version after a restart."""
        store = self.make_store()
        qa = ProfileQA(store)
        documents = docs(a="Alice likes tennis.", b="Alice owns a canoe.")
        store.sync(key("p"), documents)
        old = qa.evidence(key("p"), "What does Alice like?")

        self.world.embedding_name = "fake-embedding-2"
        self.world.extracted.clear()
        self.world.block_extraction()
        building = self.in_thread(lambda: store.sync(key("p"), documents))
        self.assertTrue(self.world.entered.wait(TIMEOUT))
        during = self.in_thread(lambda: qa.evidence(key("p"), "What does Alice like?"))()
        self.assertEqual(during, old)
        self.assertEqual((store.status(key("p")).state, store.status(key("p")).version), ("building", 1))
        with self.assertRaises(ProfileBusy):
            store.sync(key("p"), documents)
        with self.assertRaises(ProfileBusy):
            store.drop(key("p"))
        self.world.gate.set()
        status = building()
        self.assertEqual((status.state, status.version), ("ready", 2))
        self.assertEqual(sorted(self.world.extracted), sorted(d.text for d in documents))
        self.assertEqual(qa.evidence(key("p"), "What does Alice like?").version, 2)
        self.assertEqual(json.loads((self.root / "bench/p/current.json").read_text())["models"],
                         {"llm": "fake-llm", "embedding": "fake-embedding-2"})
        store.close()

        self.world.embedding_name = "fake-embedding"
        restarted = self.make_store()
        with self.assertRaisesRegex(ProfileNotIndexed, "different models"):
            ProfileQA(restarted).evidence(key("p"), "What does Alice like?")
        restarted.close()

        def directory_aware(path):
            current = path.parent / "current.json"
            if current.exists():
                record = json.loads(current.read_text())
                if path.name == f"v{record['version']}":
                    return self.world.factory(path, record["models"]["embedding"])
            return self.world.factory(path)

        aware = self.make_store(factory=directory_aware)
        self.world.block_extraction()
        building = self.in_thread(lambda: aware.sync(key("p"), documents))
        self.assertTrue(self.world.entered.wait(TIMEOUT))
        self.assertEqual(ProfileQA(aware).evidence(key("p"), "What does Alice like?").version, 2)
        closed = threading.Event()
        closing = self.in_thread(lambda: (aware.close(), closed.set()))
        self.assertFalse(closed.wait(0.3), "close returned during a build")
        self.world.gate.set()
        self.assertEqual(building().version, 3)
        closing()
        self.assertEqual(self.world.live, set())


if __name__ == "__main__":
    unittest.main()
