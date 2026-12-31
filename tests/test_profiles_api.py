import http.client
import importlib.util
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from hipporag.profiles import Answer, Evidence, Passage, ProfileBusy, ProfileNotIndexed, ProfileStatus

from test_profiles_store import SRC, TIMEOUT, FakeEmbeddingModel, FakeLLM, FakeOpenIE, World

HAS_SERVER = all(importlib.util.find_spec(name) for name in ("fastapi", "uvicorn"))
if HAS_SERVER:
    import anyio
    import uvicorn
    from fastapi.testclient import TestClient
    from starlette.applications import Starlette
    from starlette.routing import Mount

    from hipporag.profiles import api

needs_server = unittest.skipUnless(HAS_SERVER, "the optional 'profiles' extra is not installed")

PROFILE = "/v1/bench/alice"
SECRET = "Quokkaville"
EVIDENCE = Evidence(passages=[Passage(ids=["d1"], text="Alice likes tennis.", rank=1)], mode="graph", version=1)
ANSWER = Answer(text="Tennis [d1].", cited=["d1"], evidence=EVIDENCE)
READY = ProfileStatus(state="ready", version=1, documents=1, digest="abc")
V1_ROUTES = [
    ("GET", PROFILE, None),
    ("PUT", PROFILE, {"documents": [{"id": "d1", "text": "Alice likes tennis."}]}),
    ("DELETE", PROFILE, None),
    ("POST", PROFILE + "/evidence", {"question": "What?"}),
    ("POST", PROFILE + "/ask", {"question": "What?"}),
]


class FakeService:
    """Records calls; raises ``error`` when set and waits for ``gate`` in evidence when set."""

    def __init__(self):
        self.calls = []
        self.closed = 0
        self.error = None
        self.gate = None
        self.entered = threading.Event()

    def _record(self, *call):
        self.calls.append(call)
        if self.error:
            raise self.error

    def status(self, key):
        self._record("status", key.namespace, key.profile_id)
        return READY

    def sync(self, key, docs):
        self._record("sync", key.profile_id, [document.id for document in docs])
        return ProfileStatus(state="building")

    def drop(self, key):
        self._record("drop", key.profile_id)

    def evidence(self, key, question, top_k=10):
        self._record("evidence", question, top_k)
        if self.gate:
            self.entered.set()
            self.gate.wait(TIMEOUT)
        return EVIDENCE

    def ask(self, key, question, history=(), top_k=10):
        self._record("ask", question, list(history), top_k)
        return ANSWER

    def close(self):
        self.closed += 1


@contextmanager
def serving(app):
    """A real Uvicorn server on an ephemeral port; yields the port."""
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    sock = config.bind_socket()
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + TIMEOUT
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                raise RuntimeError("server did not start")
            time.sleep(0.01)
        yield sock.getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(TIMEOUT)
        sock.close()


def call(port, method, path, body=None, headers=None, **kwargs):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
    try:
        connection.request(method, path, body=body, headers=headers or {}, **kwargs)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@needs_server
class ApiTest(unittest.TestCase):
    def setUp(self):
        self.service = FakeService()

    def client(self, **kwargs):
        client = TestClient(api.create_app(self.service, **kwargs))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(list(response.json()), ["detail"])
        self.assertEqual(sorted(response.json()["detail"]), ["code", "message"])
        self.assertEqual(response.json()["detail"]["code"], code)
        self.assertNotIn(SECRET, response.text)

    def test_each_route_returns_its_success_status_and_body(self):
        """protects=the status, body and service arguments of every route;
        fails_when=a route answers with another status or body, or drops or changes an argument;
        no_claim=behaviour of the real service."""
        client = self.client()
        response = client.get("/health")
        self.assertEqual((response.status_code, response.json()), (200, {"status": "ok"}))
        response = client.get(PROFILE)
        self.assertEqual((response.status_code, response.json()), (200, READY.model_dump()))
        response = client.put(PROFILE, json={"documents": [{"id": "d1", "text": "a"}, {"id": "d2", "text": "b"}]})
        self.assertEqual((response.status_code, response.json()),
                         (202, ProfileStatus(state="building").model_dump()))
        response = client.delete(PROFILE)
        self.assertEqual((response.status_code, response.content), (204, b""))
        response = client.post(PROFILE + "/evidence", json={"question": "What?"})
        self.assertEqual((response.status_code, response.json()), (200, EVIDENCE.model_dump()))
        response = client.post(PROFILE + "/ask", json={"question": "What?"})
        self.assertEqual((response.status_code, response.json()), (200, ANSWER.model_dump()))
        client.post(PROFILE + "/ask", json={"question": "Why?", "history": ["before"], "top_k": 3})
        self.assertEqual(self.service.calls, [
            ("status", "bench", "alice"), ("sync", "alice", ["d1", "d2"]), ("drop", "alice"),
            ("evidence", "What?", 10), ("ask", "What?", [], 10), ("ask", "Why?", ["before"], 3),
        ])

    def test_listed_errors_have_their_status_and_body(self):
        """protects=the 404, 409 and 502 codes, the server log of a failed model call and its secrecy;
        fails_when=an error maps to another status or code, the log lacks the cause or the body has it;
        no_claim=which exceptions a real model client raises."""
        client = self.client()
        question = {"question": "What?"}
        self.service.error = ProfileNotIndexed(f"not indexed {SECRET}")
        for route in ("/evidence", "/ask"):
            self.assert_error(client.post(PROFILE + route, json=question), 404, "not_indexed")
        self.service.error = ProfileBusy(f"busy {SECRET}")
        body = {"documents": [{"id": "d1", "text": "a"}]}
        self.assert_error(client.put(PROFILE, json=body), 409, "building")
        self.assert_error(client.delete(PROFILE), 409, "building")
        for error in (RuntimeError(f"model down sk-key {SECRET}"), ValueError(SECRET)):
            self.service.error = error
            for route in ("/evidence", "/ask"):
                with self.assertLogs("hipporag.profiles.api", logging.ERROR) as logs:
                    response = client.post(PROFILE + route, json=question)
                self.assert_error(response, 502, "model_error")
                self.assertNotIn("sk-key", response.text)
                self.assertIn(str(error), "\n".join(logs.output))
                self.assertIn("Traceback", "\n".join(logs.output))

    def test_invalid_input_is_422_without_echoing_it(self):
        """protects=input limits before the service is called, and document text in 422 bodies;
        fails_when=invalid input reaches the service or gives 502, a boundary value is refused, or the
        response repeats the submitted input;
        no_claim=limits on history or document sizes beyond the body limit."""
        client = self.client()
        document = {"id": "d1", "text": SECRET}
        invalid = [
            ("PUT", PROFILE, {"documents": [document, document]}),
            ("PUT", PROFILE, {"documents": [{"id": "", "text": SECRET}]}),
            ("PUT", PROFILE, {"documents": [{"text": SECRET}]}),
            ("PUT", PROFILE, {"wrong": SECRET}),
            ("POST", PROFILE + "/evidence", {"question": ""}),
            ("POST", PROFILE + "/evidence", {"question": SECRET * 400}),
            ("POST", PROFILE + "/evidence", {"question": SECRET, "top_k": 0}),
            ("POST", PROFILE + "/ask", {"question": SECRET, "top_k": 201}),
            ("POST", PROFILE + "/ask", {"question": SECRET, "history": SECRET}),
            ("GET", "/v1/Bench/alice", None),
            ("GET", "/v1/bench/a.b", None),
            ("GET", "/v1/bench/alice%0A", None),
            ("DELETE", "/v1/bench/" + "a" * 81, None),
        ]
        responses = [client.request(method, path, json=body) for method, path, body in invalid]
        responses.append(client.put(PROFILE, content='{"documents": "' + SECRET,
                                    headers={"Content-Type": "application/json"}))
        for case, response in zip([*invalid, "malformed JSON"], responses):
            self.assertEqual(response.status_code, 422, f"{case}: {response.text}")
            self.assertNotIn(SECRET, response.text)
            for error in response.json()["detail"]:
                self.assertEqual(sorted(error), ["loc", "msg", "type"])
        self.assertEqual(self.service.calls, [])
        response = client.post(PROFILE + "/evidence", json={"question": "q" * 4000, "top_k": 200})
        self.assertEqual(response.status_code, 200, response.text)
        response = client.post(PROFILE + "/evidence", json={"question": "q", "top_k": 1})
        self.assertEqual(response.status_code, 200, response.text)

    def test_every_v1_route_needs_the_token(self):
        """protects=all /v1 routes with a token set, before any body is parsed, also when mounted;
        fails_when=a request without the exact token reaches the service or is validated first, a
        non-ASCII header crashes, or /health needs the token;
        no_claim=resistance to timing attacks beyond using hmac.compare_digest."""
        client = self.client(token="s3cret")
        refused = [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic s3cret"},
                   {"Authorization": "s3cret"}, {"Authorization": "Bearer "},
                   {"Authorization": b"Bearer s3cr\xc3\xa9t"}, {"Authorization": b"Bearer \xff"}]
        for method, path, body in V1_ROUTES:
            for headers in refused:
                response = client.request(method, path, json=body, headers=headers)
                self.assert_error(response, 401, "unauthorized")
                self.assertEqual(response.headers["WWW-Authenticate"], "Bearer")
        response = client.put(PROFILE, content="{not json", headers={"Content-Type": "application/json"})
        self.assert_error(response, 401, "unauthorized")
        self.assertEqual(self.service.calls, [])
        self.assertEqual(client.get("/health").status_code, 200)
        for method, path, body in V1_ROUTES:
            response = client.request(method, path, json=body, headers={"Authorization": "Bearer s3cret"})
            self.assertLess(response.status_code, 300, response.text)
        mounted = TestClient(Starlette(routes=[Mount("/api", app=api.create_app(self.service, token="s3cret"))]))
        self.assert_error(mounted.get("/api" + PROFILE), 401, "unauthorized")
        self.assertEqual(mounted.get("/api/health").status_code, 200)

    def test_body_over_the_limit_is_413_on_every_v1_route(self):
        """protects=the size limit on all /v1 routes, including those that ignore the body;
        fails_when=a larger body is accepted or a body of exactly the limit is refused;
        no_claim=bodies without Content-Length, covered by the chunked tests."""
        body = json.dumps({"question": "What?"}).encode()
        client = self.client(max_body_bytes=len(body))
        headers = {"Content-Type": "application/json"}
        for method, path, _ in V1_ROUTES:
            response = client.request(method, path, content=body + b" ", headers=headers)
            self.assert_error(response, 413, "too_large")
        self.assertEqual(self.service.calls, [])
        response = client.post(PROFILE + "/evidence", content=body, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)

    def test_chunked_body_is_cut_off_at_the_limit(self):
        """protects=server memory against a chunked body with no Content-Length;
        fails_when=the application keeps reading after the limit is passed, or does not answer 413;
        no_claim=how much the server itself buffers below the application."""
        app = api.create_app(self.service, max_body_bytes=1000)
        received, sent = [], []

        async def receive():
            received.append(1)
            if len(received) > 100:
                raise AssertionError("still reading long after the limit")
            return {"type": "http.request", "body": b"x" * 300, "more_body": True}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "PUT",
                 "scheme": "http", "path": PROFILE, "raw_path": PROFILE.encode(), "query_string": b"",
                 "root_path": "", "headers": [(b"content-type", b"application/json")],
                 "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80)}
        anyio.run(app, scope, receive, send)
        self.assertEqual(sent[0]["status"], 413)
        self.assertEqual(json.loads(sent[1]["body"])["detail"]["code"], "too_large")
        self.assertEqual(len(received), 4)
        self.assertEqual(self.service.calls, [])

    def test_chunked_body_over_a_socket_is_413(self):
        """protects=the limit as a real client of the real server sees it;
        fails_when=Uvicorn and the application accept an oversized chunked request or give another body;
        no_claim=clients that send far more than the socket buffers before reading the response."""
        with serving(api.create_app(self.service, max_body_bytes=1000)) as port:
            status, body = call(port, "PUT", PROFILE, body=iter([b"x" * 600, b"x" * 600]),
                                headers={"Content-Type": "application/json"}, encode_chunked=True)
        self.assertEqual(status, 413)
        self.assertEqual(json.loads(body)["detail"]["code"], "too_large")
        self.assertEqual(self.service.calls, [])

    def test_slow_evidence_does_not_delay_health(self):
        """protects=liveness checks while a query blocks;
        fails_when=a blocked evidence call holds /health for more than 1 second;
        no_claim=a server whose worker threads are all blocked."""
        self.service.gate = threading.Event()
        results = []
        with serving(api.create_app(self.service)) as port:
            slow = threading.Thread(target=lambda: results.append(call(
                port, "POST", PROFILE + "/evidence", body=b'{"question": "What?"}',
                headers={"Content-Type": "application/json"})[0]), daemon=True)
            slow.start()
            try:
                self.assertTrue(self.service.entered.wait(TIMEOUT))
                started = time.monotonic()
                status, _ = call(port, "GET", "/health")
                elapsed = time.monotonic() - started
                self.assertEqual((status, results), (200, []))
                self.assertLess(elapsed, 1.0)
            finally:
                self.service.gate.set()
                slow.join(TIMEOUT)
        self.assertEqual(results, [200])

    def test_lifespan_closes_the_service_once(self):
        """protects=queued builds and the root lock at shutdown;
        fails_when=shutdown leaves the service open, closes it twice or closes it early;
        no_claim=a process that is killed."""
        with TestClient(api.create_app(self.service)) as client:
            client.get(PROFILE)
            self.assertEqual(self.service.closed, 0)
        self.assertEqual(self.service.closed, 1)


@needs_server
class CommandTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "root"
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("HIPPORAG_PROFILES_TOKEN", None)
        # main() configures the root logger, which would outlast the test.
        logging_patcher = mock.patch.object(logging, "basicConfig")
        logging_patcher.start()
        self.addCleanup(logging_patcher.stop)

    def test_open_host_without_token_exits_before_binding(self):
        """protects=against serving profiles to a network without authentication;
        fails_when=the command keeps running, exits zero, creates the store or starts Uvicorn;
        no_claim=hosts that resolve to loopback by another name, which are refused too."""
        command = [sys.executable, "-m", "hipporag.profiles.api", "--root", str(self.root), "--host", "0.0.0.0"]
        environment = {**os.environ, "PYTHONPATH": SRC}
        for extra in ({}, {"HIPPORAG_PROFILES_TOKEN": ""}):
            result = subprocess.run(command, capture_output=True, text=True, timeout=120,
                                    env={**environment, **extra})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("HIPPORAG_PROFILES_TOKEN", result.stderr)
            self.assertNotIn("Uvicorn running", result.stderr)
            self.assertFalse(self.root.exists())
        for host in ("0.0.0.0", "::", "192.168.0.1", "example.com", ""):
            with mock.patch.object(uvicorn, "run") as run, mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit, msg=host) as exit_:
                    api.main(["--root", str(self.root), "--host", host])
            self.assertNotEqual(exit_.exception.code, 0)
            run.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_loopback_or_token_starts_one_worker(self):
        """protects=the defaults, the flags, the token source and the single worker;
        fails_when=a loopback host is refused without a token, the token is ignored, the flags do not
        reach the factory or more than one worker can start;
        no_claim=that the port can be bound."""
        cases = [([], None, "127.0.0.1", 8791, ("gpt-4o-mini", "text-embedding-3-small"))]
        cases += [(["--host", host], None, host, 8791, cases[0][4]) for host in ("127.0.0.2", "::1", "localhost")]
        cases.append((["--host", "0.0.0.0", "--port", "9000", "--llm_name", "l", "--embedding_name", "e"],
                      "s3cret", "0.0.0.0", 9000, ("l", "e")))
        os.environ["WEB_CONCURRENCY"] = "4"
        for flags, token, host, port, models in cases:
            os.environ.pop("HIPPORAG_PROFILES_TOKEN", None)
            if token:
                os.environ["HIPPORAG_PROFILES_TOKEN"] = token
            with mock.patch.object(uvicorn, "run") as run, \
                    mock.patch.object(api, "make_factory", wraps=api.make_factory) as factory, \
                    mock.patch.object(api, "create_app", wraps=api.create_app) as create:
                api.main(["--root", str(self.root), *flags])
            factory.assert_called_once_with(*models)
            self.assertEqual(create.call_args.args[1], token)
            self.assertEqual(run.call_args.kwargs, {"host": host, "port": port, "workers": 1})
            create.call_args.args[0].close()
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            api.main(["--root", str(self.root), "--workers", "2"])


@needs_server
class RealStoreTest(unittest.TestCase):
    """The command's factory and a real store; only the model clients are fake."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "root"
        world = self.world = World()

        def llm_class(config):
            return FakeLLM(world)

        def embedding_class(embedding_model_name, provider=None):
            def build(global_config, embedding_model_name):
                return FakeEmbeddingModel(world, dimensions=16 if embedding_model_name == "old-embedding" else 24)
            return build

        for name, fake in (("_get_llm_class", llm_class), ("_get_embedding_model_class", embedding_class),
                           ("OpenIE", lambda **kwargs: FakeOpenIE(world))):
            # hipporag.HippoRAG names the class on the package; the module is only in sys.modules.
            patcher = mock.patch.object(sys.modules["hipporag.HippoRAG"], name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    @contextmanager
    def app_client(self, llm_name, embedding_name):
        service = api.ProfileQA(api.ProfileStore(self.root, api.make_factory(llm_name, embedding_name)))
        with TestClient(api.create_app(service)) as client:
            yield client

    def poll_until_ready(self, client):
        deadline = time.monotonic() + TIMEOUT
        while (status := client.get(PROFILE).json())["state"] == "building":
            self.assertLess(time.monotonic(), deadline, "build did not finish")
            time.sleep(0.01)
        self.assertEqual(status["state"], "ready", status)
        return status

    def evidence(self, client):
        response = client.post(PROFILE + "/evidence", json={"question": "What does Alice like?"})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_put_poll_evidence_delete_with_the_real_store(self):
        """protects=the whole life of a profile over HTTP with the real store and factory;
        fails_when=a synced document is not returned with its id, or a deleted profile still answers;
        no_claim=real models, or retrieval quality."""
        with self.app_client("old-llm", "old-embedding") as client:
            self.assertEqual(client.get(PROFILE).json()["state"], "missing")
            response = client.put(PROFILE, json={"documents": [{"id": "d1", "text": "Alice likes tennis."}]})
            self.assertEqual((response.status_code, response.json()["state"]), (202, "building"))
            status = self.poll_until_ready(client)
            self.assertEqual((status["version"], status["documents"]), (1, 1))
            evidence = self.evidence(client)
            self.assertEqual([(p["ids"], p["text"]) for p in evidence["passages"]],
                             [(["d1"], "Alice likes tennis.")])
            self.assertEqual(client.delete(PROFILE).status_code, 204)
            self.assertEqual(client.delete(PROFILE).status_code, 204)
            self.assertEqual(client.get(PROFILE).json()["state"], "missing")
            response = client.post(PROFILE + "/evidence", json={"question": "What?"})
            self.assertEqual((response.status_code, response.json()["detail"]["code"]), (404, "not_indexed"))

    def test_old_version_answers_during_a_rebuild_after_a_restart_with_new_models(self):
        """protects=availability across a restart with changed models and during the rebuild;
        fails_when=the factory builds the live version with the new models, the rebuild reuses the old
        ones, evidence is not 200 during the build or a second write is not 409;
        no_claim=that a provider still serves the old models."""
        documents = {"documents": [{"id": "d1", "text": "Alice likes tennis."}]}
        with self.app_client("old-llm", "old-embedding") as client:
            client.put(PROFILE, json=documents)
            self.poll_until_ready(client)
            old = self.evidence(client)

        with self.app_client("new-llm", "new-embedding") as client:
            self.assertEqual(self.evidence(client), old)
            self.world.block_extraction()
            try:
                self.assertEqual(client.put(PROFILE, json=documents).status_code, 202)
                self.assertTrue(self.world.entered.wait(TIMEOUT))
                self.assertEqual(self.evidence(client), old)
                for response in (client.put(PROFILE, json=documents), client.delete(PROFILE)):
                    self.assertEqual((response.status_code, response.json()["detail"]["code"]), (409, "building"))
            finally:
                self.world.gate.set()
            self.assertEqual(self.poll_until_ready(client)["version"], 2)
            self.assertEqual(self.evidence(client)["version"], 2)
        record = json.loads((self.root / "bench/alice/current.json").read_text())
        self.assertEqual(record["models"], {"llm": "new-llm", "embedding": "new-embedding"})


if __name__ == "__main__":
    unittest.main()
