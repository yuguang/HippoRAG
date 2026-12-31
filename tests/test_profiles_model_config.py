import hashlib
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from hipporag.embedding_model.OpenAI import OpenAIEmbeddingModel
from hipporag.llm.openai_gpt import CacheOpenAI
from hipporag.profiles import (
    Document,
    EmbeddingSettings,
    ExtractionSettings,
    LLMSettings,
    ModelsConfig,
    PagesConfig,
    ProfileKey,
    ProfileNotIndexed,
    ProfileQA,
)

ROLES = ("extraction", "filter", "answer", "embedding")
KEYS = {f"FAKE_{role.upper()}_KEY": f"made-up-{role}-key-7f3a9" for role in ROLES}
PROFILE = ProfileKey(namespace="bench", profile_id="alice")
DOCUMENTS = [Document(id="d1", text="Alice likes tennis."), Document(id="d2", text="Alice owns a canoe.")]
QUESTION = "What does Alice like?"


class ModelServer:
    """Stands in for every model server. The first path segment tells which address was called."""

    def __init__(self):
        self.requests = []
        self.echo_key_in_embedding_error = False
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                address, kind = self.path.split("/")[1], self.path.rsplit("/", 1)[1]
                key = self.headers.get("Authorization", "").removeprefix("Bearer ")
                server.requests.append({"address": address, "kind": kind, "model": body["model"], "key": key,
                                        "body": body})
                if kind == "embeddings" and server.echo_key_in_embedding_error:
                    return self.reply(400, {"error": {"message": f"Rejected key {key}"}})
                if kind == "embeddings":
                    return self.reply(200, {
                        "object": "list", "model": body["model"],
                        "data": [{"object": "embedding", "index": i, "embedding": server.embed(text)}
                                 for i, text in enumerate(body["input"])],
                        "usage": {"prompt_tokens": 1, "total_tokens": 1},
                    })
                self.reply(200, {
                    "id": "made-up", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": server.complete(body)}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                })

            def reply(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()

    def url(self, address):
        return f"http://127.0.0.1:{self.http.server_port}/{address}/v1"

    @staticmethod
    def embed(text):
        vector = [0.01] * 16
        for word in text.lower().split():
            vector[int(hashlib.md5(word.strip(".?!,").encode()).hexdigest(), 16) % 16] += 1
        return vector

    @staticmethod
    def complete(body):
        content = body["messages"][-1]["content"]
        if "fact_before_filter" in content:
            facts = content.split("[[ ## fact_before_filter ## ]]\n", 1)[1].split("\n\n", 1)[0]
            return f"[[ ## fact_after_filter ## ]]\n{facts}\n\n[[ ## completed ## ]]"
        if content.startswith(("Passages:", "Question:")):
            return f"answer from {body['model']}"
        if "named_entities" in content:
            return json.dumps({"triples": [["Alice", "likes", "tennis"]]})
        return json.dumps({"named_entities": ["Alice", "tennis"]})

    def settings(self, **overrides):
        """Four different models at four addresses, each with its own key variable."""
        sections = {
            role: {"name": f"fake-{role}", "base_url": self.url(role), "api_key_env": f"FAKE_{role.upper()}_KEY"}
            for role in ROLES
        }
        for role, changes in overrides.items():
            sections[role] = None if changes is None else {**sections[role], **changes}
        return ModelsConfig.model_validate(sections)


def made_up_environment(test):
    patcher = mock.patch.dict(os.environ, {**KEYS, "NO_PROXY": "127.0.0.1", "OPENAI_API_KEY": "made-up-default-key"})
    patcher.start()
    test.addCleanup(patcher.stop)


class ModelCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.root = self.folder / "root"
        made_up_environment(self)
        self.server = ModelServer()
        self.addCleanup(self.server.close)

    def open_store(self, models):
        store = models.open_store(self.root)
        self.addCleanup(store.close)
        return store

    def build(self, models):
        """A store on ``models`` with the profile synced to DOCUMENTS."""
        store = self.open_store(models)
        status = store.sync(PROFILE, DOCUMENTS)
        self.assertEqual(status.state, "ready", status.error)
        return store

    def calls_since(self, start):
        return self.server.requests[start:]

    def record_clients(self):
        """Every LLM and embedding client constructed from now on."""
        clients = []

        def recording(cls, attribute):
            initialize = cls.__init__

            def record(instance, *args, **kwargs):
                initialize(instance, *args, **kwargs)
                clients.append(getattr(instance, attribute))

            patcher = mock.patch.object(cls, "__init__", record)
            patcher.start()
            self.addCleanup(patcher.stop)

        recording(CacheOpenAI, "openai_client")
        recording(OpenAIEmbeddingModel, "client")
        return clients


class ModelSettingsTest(ModelCase):
    def test_without_models_every_job_uses_the_defaults(self):
        """protects=the models used by a config file that has no models section;
        fails_when=a job gets another model than gpt-4o-mini or text-embedding-3-small;
        no_claim=that these models are reachable or suit the profile."""
        path = self.folder / "pages.json"
        path.write_text(json.dumps({"pages_dir": "p", "sources_dir": "s", "namespace": "n"}), encoding="utf-8")
        config = PagesConfig.load(path)
        self.assertEqual(config.models, ModelsConfig())
        with self.open_store(config.models)._factory(self.folder / "instance") as rag:
            llms = [rag.extraction_llm, rag.rerank_filter.llm_infer_fn.__self__, rag.qa_llm]
            self.assertEqual([llm.llm_name for llm in llms], ["gpt-4o-mini"] * 3)
            self.assertEqual(rag.embedding_model.embedding_model_name, "text-embedding-3-small")

    def test_null_filter_and_answer_use_the_extraction_model(self):
        """protects=the meaning of null (or omitted) filter and answer sections;
        fails_when=either job gets a client other than the extraction model's;
        no_claim=anything about a section that is present but empty."""
        models = self.server.settings(filter=None, answer=None)
        with self.open_store(models)._factory(self.folder / "instance") as rag:
            self.assertEqual(rag.extraction_llm.llm_name, "fake-extraction")
            self.assertIs(rag.rerank_filter.llm_infer_fn.__self__, rag.extraction_llm)
            self.assertIs(rag.qa_llm, rag.extraction_llm)
        alone = ModelsConfig.model_validate({"extraction": {"name": "other", "temperature": 1}, "answer": {}})
        self.assertEqual((alone.answer.name, alone.answer.temperature), ("gpt-4o-mini", 0))

    def test_index_id_follows_exactly_the_index_settings(self):
        """protects=which index folder a config opens;
        fails_when=a listed setting leaves the id unchanged, another setting changes it, or it is not
        the stated hash;
        no_claim=that different ids mean incompatible indexes."""
        settings = {
            "extraction": {"name": "gpt-4o-mini", "base_url": None, "temperature": 0.0, "ner_max_tokens": 2048,
                           "triple_max_tokens": 4096, "response_format": None},
            "embedding": {"name": "text-embedding-3-small", "provider": None, "base_url": None, "max_seq_len": 2048},
        }
        payload = json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8")
        base = ModelsConfig().index_id()
        self.assertEqual(base, hashlib.sha256(payload).hexdigest()[:12])
        self.assertEqual(ModelsConfig.model_validate_json('{"extraction": {"temperature": 0}}').index_id(), base)

        llm = {"name": "m", "base_url": "http://localhost:1/v1", "api_key_env": "K", "temperature": 1,
               "max_tokens": 9, "supports_max_completion_tokens": True}
        changes = {
            "extraction": (ExtractionSettings, {**llm, "ner_max_tokens": 9, "triple_max_tokens": 9,
                                                "response_format": {"type": "json_object"}}),
            "embedding": (EmbeddingSettings, {"name": "m", "provider": "openai",
                                              "base_url": "http://localhost:1/v1", "api_key_env": "K",
                                              "batch_size": 9, "max_seq_len": 9}),
            "filter": (LLMSettings, llm),
            "answer": (LLMSettings, llm),
        }
        for section, (cls, values) in changes.items():
            self.assertEqual(set(values), set(cls.model_fields), f"{section}: a setting is untested")
            for field, value in values.items():
                changed = ModelsConfig.model_validate({section: {field: value}}).index_id()
                listed = field in settings.get(section, {})
                self.assertEqual(changed != base, listed, f"{section}.{field}")

    def test_bad_settings_raise_when_the_file_loads(self):
        """protects=early failure on a mistyped config, and keys staying out of it;
        fails_when=an unknown field, an invalid value, a key in api_key_env or credentials in a URL load;
        no_claim=that every accepted value works with a provider, or that a key without punctuation
        in api_key_env is recognised."""
        path = self.folder / "pages.json"
        bad = [
            {"extra": {}},
            {"extraction": {"nmae": "m"}},
            {"answer": {"api_key": "sk-abc"}},
            {"extraction": {"api_key_env": "sk-abc"}},
            {"filter": {"api_key_env": "sk-abc"}},
            {"embedding": {"api_key_env": "sk-abc"}},
            {"answer": {"api_key_env": "NAME\n"}},
            {"answer": {"name": ""}},
            {"answer": {"temperature": 3}},
            {"filter": {"max_tokens": 0}},
            {"extraction": {"ner_max_tokens": 0}},
            {"extraction": {"triple_max_tokens": 0}},
            {"extraction": {"response_format": "json"}},
            {"embedding": {"provider": "nobody"}},
            {"embedding": {"batch_size": 0}},
            {"embedding": {"max_seq_len": 0}},
            {"extraction": {"base_url": "localhost:8000/v1"}},
            {"answer": {"base_url": "https://user:secret@example.com/v1"}},
            {"embedding": {"base_url": "https://example.com/v1?api_key=secret"}},
        ]
        for models in bad:
            path.write_text(json.dumps({"pages_dir": "p", "sources_dir": "s", "namespace": "n", "models": models}),
                            encoding="utf-8")
            with self.assertRaises(ValidationError, msg=repr(models)):
                PagesConfig.load(path)

    def test_every_client_is_closed_also_after_a_failed_construction(self):
        """protects=HTTP clients from leaking when a store closes or a build of an instance fails;
        fails_when=any constructed client stays open, or one instance's close shuts another's;
        no_claim=anything about providers other than the OpenAI-compatible ones."""
        clients = self.record_clients()
        store = self.build(self.server.settings())
        clients.clear()
        ProfileQA(store).ask(PROFILE, QUESTION)
        self.assertEqual(len(clients), 4)
        self.assertFalse(any(client.is_closed() for client in clients))
        store.close()
        self.assertTrue(all(client.is_closed() for client in clients))

        clients.clear()
        shared = self.server.settings(filter=None, answer=None)
        store = self.open_store(shared)
        factory = store._factory
        first, second = factory(self.folder / "first"), factory(self.folder / "second")
        first.close()
        first.close()
        self.assertFalse(second.qa_llm.openai_client.is_closed())
        second.close()
        self.assertTrue(all(client.is_closed() for client in clients))
        store.close()

        for failing, expected in (("answer", 3), ("filter", 2), ("embedding", 1)):
            clients.clear()
            models = self.server.settings(**{failing: {"api_key_env": "UNSET_FAKE_KEY"}})
            store = self.open_store(models)
            factory = store._factory
            with self.assertRaisesRegex(ValueError, "UNSET_FAKE_KEY"):
                factory(self.folder / failing)
            self.assertEqual(len(clients), expected, failing)
            self.assertTrue(all(client.is_closed() for client in clients), failing)
            store.close()  # the next case opens the same folder


class ModelServerTest(ModelCase):
    def test_each_job_reaches_its_own_server_with_its_model_and_key(self):
        """protects=routing of each of the four jobs to its configured server, model and key;
        fails_when=a job's request goes to another address or carries another model name or key;
        no_claim=answer quality, or how real providers treat these requests."""
        store = self.build(self.server.settings(extraction={"response_format": {"type": "json_object"},
                                                            "ner_max_tokens": 111, "triple_max_tokens": 222}))
        build = self.calls_since(0)
        self.assertEqual({call["address"] for call in build}, {"extraction", "embedding"})
        self.assertEqual(sorted(call["body"]["max_tokens"] for call in build if call["address"] == "extraction"),
                         [111, 111, 222, 222])
        start = len(build)
        answer = ProfileQA(store).ask(PROFILE, QUESTION)
        self.assertEqual(answer.text, "answer from fake-answer")
        self.assertEqual(answer.evidence.mode, "graph")
        query = self.calls_since(start)
        self.assertEqual({call["address"] for call in query}, {"filter", "answer", "embedding"})
        for call in build + query:
            self.assertEqual(call["model"], f"fake-{call['address']}", call["address"])
            self.assertEqual(call["key"], KEYS[f"FAKE_{call['address'].upper()}_KEY"], call["address"])
            self.assertEqual(call["kind"] == "embeddings", call["address"] == "embedding")

    def test_filter_and_answer_changes_reuse_the_index(self):
        """protects=cheap comparison of filter and answer models;
        fails_when=a sync after changing only them calls a model, or a query still uses, or returns
        the cached reply of, the previous model;
        no_claim=anything about changes to the extraction or embedding models."""
        store = self.build(self.server.settings())
        ProfileQA(store).ask(PROFILE, QUESTION)
        store.close()
        for role in ("answer", "filter"):
            changed = self.server.settings(**{role: {"name": f"new-{role}"}})
            start = len(self.server.requests)
            store = self.open_store(changed)
            status = store.sync(PROFILE, DOCUMENTS)
            self.assertEqual((status.state, status.version), ("ready", 1))
            self.assertEqual(self.calls_since(start), [], role)
            answer = ProfileQA(store).ask(PROFILE, QUESTION)
            self.assertIn(f"new-{role}", [call["model"] for call in self.calls_since(start)])
            self.assertEqual(answer.text, "answer from new-answer" if role == "answer" else "answer from fake-answer")
            store.close()

    def test_index_model_changes_open_another_folder(self):
        """protects=a built index when the extraction or embedding model or address changes;
        fails_when=the profile is not missing, the old folder changes, or changing back rebuilds;
        no_claim=deletion of the folders that are no longer used."""
        original = self.server.settings()
        self.build(original).close()
        folder = self.root / f"models-{original.index_id()}"
        self.assertEqual(json.loads((folder / "models.json").read_text(encoding="utf-8"))["extraction"]["name"],
                         "fake-extraction")

        def contents():
            return {path.relative_to(folder): path.read_bytes() for path in folder.rglob("*") if path.is_file()}

        before = contents()
        changes = [("extraction", {"name": "other"}), ("extraction", {"base_url": self.server.url("moved")}),
                   ("embedding", {"name": "other"}), ("embedding", {"base_url": self.server.url("moved")})]
        for role, change in changes:
            store = self.open_store(self.server.settings(**{role: change}))
            self.assertEqual(store.status(PROFILE).state, "missing", (role, change))
            with self.assertRaises(ProfileNotIndexed):
                ProfileQA(store).ask(PROFILE, QUESTION)
            status = store.sync(PROFILE, DOCUMENTS)
            self.assertEqual(status.state, "ready", status.error)
            store.close()
            self.assertEqual(contents(), before, (role, change))
        start = len(self.server.requests)
        store = self.open_store(original)
        self.assertEqual(store.status(PROFILE).state, "ready")
        self.assertEqual(store.sync(PROFILE, DOCUMENTS).state, "ready")
        self.assertEqual(self.calls_since(start), [])

    def test_no_key_value_is_written_under_the_root(self):
        """protects=API keys from reaching disk in indexes, caches, models.json or error records;
        fails_when=any file under the root holds a key, also when a server's error message repeats it;
        no_claim=logs, or keys that a model writes into its reply."""
        store = self.build(self.server.settings())
        ProfileQA(store).ask(PROFILE, QUESTION)
        self.server.echo_key_in_embedding_error = True
        status = store.sync(PROFILE, [*DOCUMENTS, Document(id="d3", text="Alice visits Lisbon.")])
        self.assertEqual(status.state, "failed")
        self.assertIn("Rejected key", status.error)
        contents = b"".join(path.read_bytes() for path in self.root.rglob("*") if path.is_file())
        for expected in (b"fake-extraction", b"answer from fake-answer", b"Rejected key"):
            self.assertIn(expected, contents)
        for key in KEYS.values():
            self.assertNotIn(key.encode(), contents)
        self.assertNotIn("made-up-embedding-key", status.error)


if __name__ == "__main__":
    unittest.main()
