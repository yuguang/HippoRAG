import os
import subprocess
import sys
import unittest

from hipporag.profiles import Document, ProfileBusy, ProfileNotIndexed, ProfileQA

from test_profiles_store import SRC, TIMEOUT, StoreCase, docs, key


class ProfileQATest(StoreCase):
    def setUp(self):
        super().setUp()
        self.store = self.make_store()
        self.qa = ProfileQA(self.store)
        self.addCleanup(self.qa.close)

    def test_mode_is_dense_when_reranking_raises(self):
        """protects=the only signal that graph retrieval was not used;
        fails_when=a silent dense fallback is reported as graph, or graph search as dense;
        no_claim=that graph results are better than dense ones."""
        self.store.sync(key("p"), docs(a="Alice likes tennis.", b="Alice owns a canoe."))
        self.assertEqual(self.qa.evidence(key("p"), "What does Alice like?").mode, "graph")
        self.world.rerank_error = True
        evidence = self.qa.evidence(key("p"), "What does Alice own?", top_k=1)
        self.assertEqual(evidence.mode, "dense")
        self.assertEqual([passage.rank for passage in evidence.passages], [1])

    def test_identical_texts_come_back_as_one_passage_with_both_ids(self):
        """protects=attribution of a shared chunk, with metadata of the first id;
        fails_when=a duplicate text is returned twice or an id is lost;
        no_claim=deduplication of texts that differ at all."""
        text = "Alice likes tennis."
        self.store.sync(key("p"), [
            Document(id="b", text=text, metadata={"from": "b"}),
            Document(id="a", text=text, metadata={"from": "a"}),
        ])
        passages = self.qa.evidence(key("p"), "What does Alice like?").passages
        self.assertEqual([(p.ids, p.text, p.rank, p.metadata) for p in passages],
                         [(["a", "b"], text, 1, {"from": "a"})])
        self.assertEqual(len(self.world.extracted), 1)

    def test_unknown_and_dropped_profiles_raise_profile_not_indexed(self):
        """protects=the not-indexed error before the first build and after drop, and queued sync states;
        fails_when=an unknown profile returns results or creates folders, sync blocks its caller, or a
        second sync or drop is accepted during a build;
        no_claim=ordering between builds queued for different profiles."""
        with self.assertRaises(ProfileNotIndexed):
            self.qa.evidence(key("p"), "Anything?")
        with self.assertRaises(ProfileNotIndexed):
            self.qa.ask(key("p"), "Anything?")
        self.assertEqual(self.qa.status(key("p")).state, "missing")
        self.assertFalse((self.root / "bench").exists())

        documents = docs(a="Alice likes tennis.")
        self.world.block_extraction()
        self.assertEqual(self.qa.sync(key("p"), documents).state, "building")
        self.assertEqual(self.qa.sync(key("q"), documents).state, "building")
        self.assertTrue(self.world.entered.wait(TIMEOUT))
        for profile in (key("p"), key("q")):
            self.assertEqual(self.qa.status(profile).state, "building")
            with self.assertRaises(ProfileBusy):
                self.qa.sync(profile, documents)
            with self.assertRaises(ProfileBusy):
                self.qa.drop(profile)
        with self.assertRaises(ProfileNotIndexed):
            self.qa.evidence(key("p"), "Anything?")
        self.world.gate.set()
        self.in_thread(self.qa.close)()
        self.assertEqual(self.world.live, set())

        store = self.make_store()
        qa = ProfileQA(store)
        self.addCleanup(qa.close)
        self.assertEqual((qa.status(key("p")).state, qa.status(key("q")).state), ("ready", "ready"))
        qa.evidence(key("p"), "Anything?")
        qa.drop(key("p"))
        self.assertEqual(qa.status(key("p")).state, "missing")
        with self.assertRaises(ProfileNotIndexed):
            qa.evidence(key("p"), "Anything?")

    def test_import_works_without_fastapi_or_mcp(self):
        """protects=use of the library without the optional server dependencies;
        fails_when=importing hipporag.profiles imports fastapi or mcp;
        no_claim=anything about the rest of the dependency list."""
        script = (
            "import sys; sys.modules['fastapi'] = None; sys.modules['mcp'] = None\n"
            "import hipporag.profiles\n"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                                timeout=120, env={**os.environ, "PYTHONPATH": SRC})
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_ask_cites_only_returned_ids_and_searches_with_recent_history(self):
        """protects=citations, the history window and the answer prompt;
        fails_when=an id that was not returned is cited, a returned one is missed, older history reaches
        the search or the prompt lacks the passages and rules;
        no_claim=that a real model follows the prompt or cites truthfully."""
        self.store.sync(key("p"), docs(
            a="Alice likes tennis.", b="Alice owns a canoe.", **{"c:1": "Alice visits Lisbon."}))
        self.world.answer = "She sails [b, c:1] and plays [a] [zzz] [a]; see d."
        self.world.encoded.clear()
        answer = self.qa.ask(key("p"), "And sports?", history=["first turn", "second turn", "third turn"])

        self.assertEqual(answer.text, self.world.answer)
        self.assertEqual(answer.cited, ["b", "c:1", "a"])
        self.assertEqual(sorted(i for p in answer.evidence.passages for i in p.ids), ["a", "b", "c:1"])
        self.assertIn("second turn\nthird turn\nAnd sports?", self.world.encoded)
        self.assertFalse(any("first turn" in text for text in self.world.encoded))
        system, user = self.world.prompts[-1]
        for rule in ("third person", "only the passages", "square brackets", "do not answer"):
            self.assertIn(rule, system["content"])
        for expected in ("[a] Alice likes tennis.", "[c:1] Alice visits Lisbon.", "And sports?"):
            self.assertIn(expected, user["content"])

        only = self.qa.ask(key("p"), "And sports?", top_k=1)
        self.assertEqual(only.cited, [i for i in ["b", "c:1", "a"] if i in only.evidence.passages[0].ids])


if __name__ == "__main__":
    unittest.main()
