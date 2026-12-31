import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

from ..HippoRAG import HippoRAG
from ..utils.misc_utils import compute_mdhash_id
from .models import Answer, Document, Evidence, Passage, ProfileBusy, ProfileKey, ProfileStatus
from .store import ProfileStore, check_documents

logger = logging.getLogger(__name__)

ANSWER_PROMPT = (
    "You answer questions about a person, using passages from their profile. Refer to the person in the "
    "third person. Use only the passages as evidence; earlier conversation only helps you understand the "
    "question. Cite the ids of the passages you rely on in square brackets, exactly as they are shown. "
    "If the passages do not answer the question, say so."
)


def _cited(text: str, ids: Sequence[str]) -> list[str]:
    """The given ids that appear in square brackets, alone or as a list, in order of first appearance."""
    positions: dict[str, tuple[int, int]] = {}
    for group in re.finditer(r"\[([^\[\]]*)\]", text):
        for index, item in enumerate(re.split(r"[,;]", group.group(1))):
            positions.setdefault(item.strip(), (group.start(), index))
    for document_id in ids:  # ids that themselves contain brackets or separators
        start = text.find(f"[{document_id}]")
        if start >= 0:
            positions[document_id] = min((start, 0), positions.get(document_id, (start, 0)))
    return sorted((document_id for document_id in ids if document_id in positions), key=positions.__getitem__)


class ProfileQA:
    """Retrieval, answers and queued builds over a ProfileStore, which ``close`` also closes."""

    def __init__(self, store: ProfileStore):
        self.store = store
        self._builder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="profile-build")
        self._lock = threading.Lock()
        self._pending: set[ProfileKey] = set()  # queued, building or being dropped here
        self._errors: dict[ProfileKey, str] = {}  # queued syncs that failed outside the build

    def evidence(self, key: ProfileKey, question: str, top_k: int = 10) -> Evidence:
        with self.store.open(key) as (rag, version):
            return self._search(rag, version, key, question, top_k)

    def ask(self, key: ProfileKey, question: str, history: Sequence[str] = (), top_k: int = 10) -> Answer:
        recent = list(history[-2:])
        with self.store.open(key) as (rag, version):
            evidence = self._search(rag, version, key, "\n".join([*recent, question]), top_k)
            sections = ["Passages:"]
            sections += [" ".join(f"[{i}]" for i in passage.ids) + f" {passage.text}" for passage in evidence.passages]
            if recent:
                sections.append("Earlier conversation:\n" + "\n".join(recent))
            sections.append(f"Question: {question}")
            text = rag.qa_llm.infer(messages=[
                {"role": "system", "content": ANSWER_PROMPT},
                {"role": "user", "content": "\n\n".join(sections)},
            ])[0]
        returned = [document_id for passage in evidence.passages for document_id in passage.ids]
        return Answer(text=text, cited=_cited(text, returned), evidence=evidence)

    def sync(self, key: ProfileKey, docs: Sequence[Document]) -> ProfileStatus:
        """Queues the build on one background thread and returns at once."""
        documents, _ = check_documents(docs)
        with self._lock:
            status = self.store.status(key)
            if key in self._pending or status.state == "building":
                raise ProfileBusy(f"Profile {key.namespace}/{key.profile_id} is already being built or dropped.")
            self._builder.submit(self._build, key, documents)  # raises after close
            self._pending.add(key)
            self._errors.pop(key, None)
        return status.model_copy(update={"state": "building", "error": None})

    def status(self, key: ProfileKey) -> ProfileStatus:
        with self._lock:
            pending = key in self._pending
            error = self._errors.get(key)
        status = self.store.status(key)
        if pending:
            return status.model_copy(update={"state": "building", "error": None})
        if error:
            return status.model_copy(update={"state": "failed", "error": error})
        return status

    def drop(self, key: ProfileKey) -> None:
        with self._lock:
            if key in self._pending:
                raise ProfileBusy(f"Profile {key.namespace}/{key.profile_id} is already being built or dropped.")
            self._pending.add(key)
        try:
            self.store.drop(key)
            with self._lock:
                self._errors.pop(key, None)
        finally:
            with self._lock:
                self._pending.discard(key)

    def close(self) -> None:
        """Waits for every queued build, then closes the store."""
        self._builder.shutdown(wait=True)
        self.store.close()

    def _build(self, key: ProfileKey, documents: list[Document]) -> None:
        try:
            self.store.sync(key, documents)
        except Exception as exc:
            logger.exception("Queued sync of profile %s/%s failed", key.namespace, key.profile_id)
            with self._lock:
                self._errors[key] = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._pending.discard(key)

    def _search(self, rag: HippoRAG, version: int, key: ProfileKey, query: str, top_k: int) -> Evidence:
        solution = rag.retrieve([query], num_to_retrieve=top_k)[0]
        documents = self.store._documents(key)
        passages = []
        for rank, text in enumerate(solution.docs, start=1):
            ids, metadata = documents[compute_mdhash_id(text, prefix="chunk-")]
            passages.append(Passage(ids=ids, text=text, rank=rank, metadata=metadata))
        return Evidence(passages=passages, mode="graph" if solution.graph_seeds else "dense", version=version)
