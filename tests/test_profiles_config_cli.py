import contextlib
import importlib.util
import io
import json
import logging
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from test_profiles_model_config import KEYS, ModelServer, made_up_environment

HAS_SERVER = all(importlib.util.find_spec(name) for name in ("fastapi", "uvicorn"))
if HAS_SERVER:
    from fastapi.testclient import TestClient

    from hipporag.profiles import api

PROFILE = "/v1/bench/alice"


@unittest.skipUnless(HAS_SERVER, "the optional 'profiles' extra is not installed")
class ConfigOptionTest(unittest.TestCase):
    def test_config_serves_its_models_and_rejects_bad_input_before_binding(self):
        """protects=hipporag-profiles --config: the models served, and startup errors;
        fails_when=a job bypasses its configured server, or a model flag or an invalid file is accepted,
        exits zero, reaches uvicorn or prints a rejected value;
        no_claim=behaviour of a real socket or real providers."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name).resolve()
        made_up_environment(self)
        server = ModelServer()
        self.addCleanup(server.close)

        def write(name, models):
            path = folder / name
            path.write_text(json.dumps({"pages_dir": "p", "sources_dir": "s", "namespace": "n", "models": models}),
                            encoding="utf-8")
            return str(path)

        config = write("pages.json", server.settings().model_dump())
        root = str(folder / "root")
        answers = []

        def serve(app, **options):
            with TestClient(app) as client:
                self.assertEqual(client.post(PROFILE + "/ask", json={"question": "What?"}).status_code, 404)
                client.put(PROFILE, json={"documents": [{"id": "d1", "text": "Alice likes tennis."}]})
                deadline = time.monotonic() + 30
                while (state := client.get(PROFILE).json())["state"] == "building" and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(state["state"], "ready", state["error"])
                answers.append(client.post(PROFILE + "/ask", json={"question": "What does Alice like?"}).json()["text"])

        root_logger = logging.getLogger()
        handlers, level = root_logger.handlers[:], root_logger.level
        self.addCleanup(lambda: (setattr(root_logger, "handlers", handlers), root_logger.setLevel(level)))
        with mock.patch.object(api.uvicorn, "run", side_effect=serve) as run:
            api.main(["--root", root, "--config", config])
            run.assert_called_once()
        self.assertEqual(answers, ["answer from fake-answer"])
        self.assertEqual({call["address"] for call in server.requests}, {"extraction", "filter", "answer", "embedding"})
        self.assertEqual({call["key"] for call in server.requests}, set(KEYS.values()))

        bad = [
            (["--config", config, "--llm_name", "gpt-4o-mini"], "cannot be combined"),
            (["--config", config, "--embedding_name", "text-embedding-3-small"], "cannot be combined"),
            (["--config", write("key.json", {"answer": {"api_key_env": "sk-abc"}})], "api_key_env"),
            (["--config", write("unknown.json", {"answr": {}})], "answr"),
            (["--config", str(folder / "absent.json")], "absent.json"),
        ]
        for arguments, message in bad:
            stderr = io.StringIO()
            with mock.patch.object(api.uvicorn, "run") as run, contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit, msg=arguments) as raised:
                    api.main(["--root", root, *arguments])
            run.assert_not_called()
            self.assertNotEqual(raised.exception.code, 0)
            self.assertIn(message, stderr.getvalue())
            self.assertNotIn("sk-abc", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
