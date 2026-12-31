"""Versioned on-disk HippoRAG indexes, one per profile.

Layout: ``<root>/<namespace>/<profile_id>/`` holds ``v<N>/`` (the index), ``current.json`` (which
version is live) and, after a failed build, ``status.json``.
"""
import hashlib
import json
import logging
import os
import re
import shutil
import threading
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Sequence

from filelock import FileLock, Timeout

from ..HippoRAG import HippoRAG
from ..utils.misc_utils import compute_mdhash_id
from .models import Document, ProfileBusy, ProfileKey, ProfileNotIndexed, ProfileStatus, Usage

logger = logging.getLogger(__name__)

_VERSION_DIR = re.compile(r"v\d+")


def check_documents(docs: Sequence[Document]) -> tuple[list[Document], str]:
    """Returns the documents sorted by id and their digest; rejects duplicate ids."""
    documents = sorted(docs, key=lambda document: document.id)
    if len({document.id for document in documents}) != len(documents):
        raise ValueError("Document ids must be unique within a sync.")
    payload = json.dumps([document.model_dump() for document in documents], sort_keys=True)
    return documents, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(payload, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def _remove_stale_versions(folder: Path, current: dict | None) -> None:
    """Deletes every version folder except the live one, such as leftovers of an interrupted build."""
    live = f"v{current['version']}" if current else None
    for child in folder.iterdir():
        if child.is_dir() and _VERSION_DIR.fullmatch(child.name) and child.name != live:
            shutil.rmtree(child)


def _models(rag: HippoRAG) -> dict:
    return {"llm": rag.global_config.llm_name, "embedding": rag.global_config.embedding_model_name}


def _close_quietly(rag: HippoRAG) -> None:
    try:
        rag.close()
    except Exception:
        logger.exception("Failed to close a HippoRAG instance")


class _Slot:
    """A loaded (or loading) instance in the pool."""

    def __init__(self):
        self.rag: HippoRAG | None = None
        self.in_use = True


class ProfileStore:
    """Holds one HippoRAG index per profile under ``root``.

    ``factory(path)`` must return a HippoRAG with a new BaseConfig whose ``save_dir`` is ``path``, using
    the parquet vector store. A version is only queried with the models that built it. To keep serving
    the old version after a restart with new models, the factory must build an existing version folder
    with the models recorded in ``path.parent / "current.json"``; otherwise queries raise
    ProfileNotIndexed until the next sync rebuilds the profile.

    At most ``max_open`` instances stay loaded for queries; a build uses one more while it runs. Do not
    nest ``open`` calls or call ``close`` inside one: a thread would wait for itself.
    """

    def __init__(self, root: Path, factory: Callable[[Path], HippoRAG], max_open: int = 4):
        if max_open < 1:
            raise ValueError("max_open must be at least 1.")
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._factory = factory
        self._max_open = max_open
        # Guards everything below. Lock order: a profile lock first, then this condition.
        self._condition = threading.Condition()
        self._profile_locks: dict[ProfileKey, threading.Lock] = {}
        self._pool: "OrderedDict[ProfileKey, _Slot]" = OrderedDict()  # least recently used first
        self._writers: set[ProfileKey] = set()  # profiles being built or dropped
        self._closed = False
        self._root_lock = FileLock(str(self._root / ".lock"), thread_local=False)
        try:
            self._root_lock.acquire(timeout=0)
        except Timeout as exc:
            raise RuntimeError(f"Profile root {self._root} is already in use by another ProfileStore.") from exc
        for folder in self._root.glob("*/*"):
            # Only folders this store wrote; anything else under root is left alone.
            if (folder / "current.json").is_file() or (folder / "status.json").is_file():
                _remove_stale_versions(folder, _read_json(folder / "current.json"))

    def status(self, key: ProfileKey) -> ProfileStatus:
        folder = self._folder(key)
        with self._condition:
            building = key in self._writers
        current = _read_json(folder / "current.json")
        failure = _read_json(folder / "status.json")
        fields = {}
        if current:
            fields = {"version": current["version"], "documents": len(current["documents"]),
                      "digest": current["digest"], "usage": current["usage"]}
        if building:
            return ProfileStatus(state="building", **fields)
        if failure:
            return ProfileStatus(state="failed", **{**fields, **failure})
        return ProfileStatus(state="ready" if current else "missing", **fields)

    @contextmanager
    def open(self, key: ProfileKey) -> Iterator[tuple[HippoRAG, int]]:
        """Yields the profile's instance and version; no other caller or swap touches it meanwhile."""
        with self._profile_lock(key):
            with self._condition:
                self._check_open()
            folder = self._folder(key)
            current = _read_json(folder / "current.json")
            if current is None:
                raise ProfileNotIndexed(f"Profile {key.namespace}/{key.profile_id} is not indexed.")
            slot = self._acquire(key, folder, current)
            try:
                yield slot.rag, current["version"]
            finally:
                with self._condition:
                    slot.in_use = False
                    self._condition.notify_all()

    def sync(self, key: ProfileKey, docs: Sequence[Document]) -> ProfileStatus:
        """Makes the profile hold exactly ``docs``. A failed build is reported in the returned status."""
        documents, digest = check_documents(docs)
        with self._writing(key) as profile_lock:
            if documents:
                self._build(key, profile_lock, documents, digest)
            else:
                self._remove(key, profile_lock)
        return self.status(key)

    def drop(self, key: ProfileKey) -> None:
        with self._writing(key) as profile_lock:
            self._remove(key, profile_lock)

    def close(self) -> None:
        """Waits for current builds and queries, then closes every instance and releases the root."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            while self._writers or any(slot.in_use for slot in self._pool.values()):
                self._condition.wait()
            for key in list(self._pool):
                self._evict(key)
            self._root_lock.release()

    def _documents(self, key: ProfileKey) -> dict[str, tuple[list[str], dict]]:
        """Maps each chunk id of the live version to its document ids and the first one's metadata.

        Call only inside ``open(key)``, so that the version cannot change.
        """
        chunks: dict[str, tuple[list[str], dict]] = {}
        for document_id, entry in sorted(_read_json(self._folder(key) / "current.json")["documents"].items()):
            chunks.setdefault(entry["chunk"], ([], entry["metadata"]))[0].append(document_id)
        return chunks

    def _folder(self, key: ProfileKey) -> Path:
        return self._root / key.namespace / key.profile_id

    def _profile_lock(self, key: ProfileKey) -> threading.Lock:
        with self._condition:
            return self._profile_locks.setdefault(key, threading.Lock())

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ProfileStore is closed.")

    @contextmanager
    def _writing(self, key: ProfileKey) -> Iterator[threading.Lock]:
        with self._condition:
            self._check_open()
            if key in self._writers:
                raise ProfileBusy(f"Profile {key.namespace}/{key.profile_id} is already being built or dropped.")
            self._writers.add(key)
        try:
            yield self._profile_lock(key)
        finally:
            with self._condition:
                self._writers.discard(key)
                self._condition.notify_all()

    def _acquire(self, key: ProfileKey, folder: Path, current: dict) -> _Slot:
        with self._condition:
            while True:
                self._check_open()
                slot = self._pool.get(key)
                if slot is not None:
                    slot.in_use = True
                    self._pool.move_to_end(key)
                    return slot
                if len(self._pool) < self._max_open:
                    break
                idle = next((other for other, held in self._pool.items() if not held.in_use), None)
                if idle is not None:
                    self._evict(idle)
                    break
                self._condition.wait()
            slot = self._pool[key] = _Slot()
        try:
            rag = self._load(folder / f"v{current['version']}")
            if _models(rag) != current["models"]:
                _close_quietly(rag)
                raise ProfileNotIndexed(
                    f"Profile {key.namespace}/{key.profile_id} was indexed with different models "
                    f"({current['models']}); sync it to rebuild."
                )
            slot.rag = rag
        except BaseException:
            with self._condition:
                del self._pool[key]
                self._condition.notify_all()
            raise
        return slot

    def _evict(self, key: ProfileKey) -> None:
        """Closes an instance that is not in use. The condition must be held."""
        slot = self._pool.pop(key, None)
        if slot is not None and slot.rag is not None:
            _close_quietly(slot.rag)
            self._condition.notify_all()

    def _load(self, path: Path) -> HippoRAG:
        rag = self._factory(path)
        config = rag.global_config
        if config.vector_store_type != "parquet" or Path(config.save_dir).resolve() != path:
            _close_quietly(rag)
            raise ValueError("The factory must use the parquet vector store and the given path as save_dir.")
        return rag

    def _build(self, key: ProfileKey, profile_lock: threading.Lock, documents: list[Document], digest: str) -> None:
        folder = self._folder(key)
        folder.mkdir(parents=True, exist_ok=True)
        current = _read_json(folder / "current.json")
        _remove_stale_versions(folder, current)
        version = current["version"] + 1 if current else 1
        target = folder / f"v{version}"
        usage = Usage().model_dump()
        rag = None
        try:
            # Built on the empty folder first, which is the only way to learn the factory's models.
            rag = self._load(target)
            models = _models(rag)
            same_models = current is not None and current["models"] == models
            if same_models:
                rag.close()
                rag = None
                shutil.rmtree(target)
                if current["digest"] == digest:
                    (folder / "status.json").unlink(missing_ok=True)
                    return
                # Queries keep using the old version meanwhile; skip the files they may be writing.
                shutil.copytree(folder / f"v{current['version']}", target,
                                ignore=shutil.ignore_patterns("llm_cache", "*.lock", "*.tmp"))
                rag = self._load(target)
            self._index(rag, documents, usage)
            rag.close()
            rag = None
            if (target / "llm_cache").exists():
                shutil.rmtree(target / "llm_cache")
            record = {
                "version": version,
                "digest": digest,
                "models": models,
                "documents": {
                    document.id: {"chunk": compute_mdhash_id(document.text, prefix="chunk-"),
                                  "metadata": document.metadata}
                    for document in documents
                },
                "usage": usage,
            }
            with profile_lock:
                with self._condition:
                    self._evict(key)
                _write_json(folder / "current.json", record)
        except BaseException as exc:
            if rag is not None:
                _close_quietly(rag)
            shutil.rmtree(target, ignore_errors=True)
            if not isinstance(exc, Exception):
                raise
            logger.exception("Failed to build profile %s/%s", key.namespace, key.profile_id)
            _write_json(folder / "status.json", {"error": f"{type(exc).__name__}: {exc}", "usage": usage})
            return
        (folder / "status.json").unlink(missing_ok=True)
        _remove_stale_versions(folder, record)

    def _index(self, rag: HippoRAG, documents: list[Document], usage: dict) -> None:
        """Turns the instance's corpus into the documents' texts, adding its LLM use to ``usage``."""
        extract = rag.openie.batch_openie

        def counted_extract(rows):
            ner, triples = extract(rows)
            for output in [*ner.values(), *triples.values()]:
                if not output.metadata.get("cache_hit"):
                    usage["llm_calls"] += 1
                    usage["prompt_tokens"] += output.metadata.get("prompt_tokens", 0)
                    usage["completion_tokens"] += output.metadata.get("completion_tokens", 0)
            return ner, triples

        rag.openie.batch_openie = counted_extract
        texts = list(dict.fromkeys(document.text for document in documents))
        desired = set(texts)
        removed = [text for text in rag.chunk_embedding_store.get_all_texts() if text not in desired]
        if removed:
            rag.delete(removed)
        rag.index(texts)
        if rag.chunk_embedding_store.get_all_texts() != desired:
            raise RuntimeError("The index does not hold exactly the given texts; each document must stay one chunk.")

    def _remove(self, key: ProfileKey, profile_lock: threading.Lock) -> None:
        folder = self._folder(key)
        with profile_lock:
            with self._condition:
                self._evict(key)
            if folder.exists():
                (folder / "current.json").unlink(missing_ok=True)
                shutil.rmtree(folder)
