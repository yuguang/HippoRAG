"""HTTP access to ProfileQA (``hipporag-profiles``). Needs the optional ``profiles`` extra."""
import argparse
import hmac
import ipaddress
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Callable, Sequence

try:
    import uvicorn
    from fastapi import APIRouter, Depends, FastAPI, Path as PathParameter, Request, Response
    from fastapi.concurrency import run_in_threadpool
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from fastapi.routing import APIRoute
except ImportError as exc:  # pragma: no cover - depends on the optional extra
    raise ImportError(
        "The HippoRAG profile server requires the optional 'profiles' dependencies (fastapi and uvicorn). "
        "Install them with: pip install 'hipporag[profiles]'"
    ) from exc

from pydantic import BaseModel, Field, ValidationError, field_validator

from ..HippoRAG import HippoRAG
from ..utils.config_utils import BaseConfig
from .models import _NAME_PATTERN, Answer, Document, Evidence, ProfileBusy, ProfileKey, ProfileNotIndexed, ProfileStatus
from .pages import PagesConfig
from .service import ProfileQA
from .store import ProfileStore

logger = logging.getLogger(__name__)

TOKEN_ENV = "HIPPORAG_PROFILES_TOKEN"


class SyncRequest(BaseModel):
    documents: list[Document]

    @field_validator("documents")
    @classmethod
    def _unique_ids(cls, documents: list[Document]) -> list[Document]:
        if len({document.id for document in documents}) != len(documents):
            raise ValueError("Document ids must be unique within a sync.")
        return documents


class EvidenceRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=10, ge=1, le=200)


class AskRequest(EvidenceRequest):
    history: list[str] = []


def _error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"detail": {"code": code, "message": message}}, status_code=status, headers=headers)


def _key(
    namespace: Annotated[str, PathParameter(pattern=_NAME_PATTERN)],
    profile_id: Annotated[str, PathParameter(pattern=_NAME_PATTERN)],
) -> ProfileKey:
    return ProfileKey(namespace=namespace, profile_id=profile_id)


def _guarded_route(token: str | None, max_body_bytes: int) -> type[APIRoute]:
    """A route class that authenticates and reads the body, up to the limit, before FastAPI parses it."""
    # Header values arrive as latin-1 text, so encoding them back gives the bytes that were sent.
    expected = token.encode("utf-8", "surrogateescape") if token else None

    class GuardedRoute(APIRoute):
        def get_route_handler(self):
            handle = super().get_route_handler()

            async def guarded(request: Request):
                if expected is not None:
                    scheme, _, credentials = request.headers.get("authorization", "").encode("latin-1").partition(b" ")
                    if scheme.lower() != b"bearer" or not hmac.compare_digest(credentials, expected):
                        return _error(401, "unauthorized", "A valid bearer token is required.",
                                      {"WWW-Authenticate": "Bearer"})
                too_large = _error(413, "too_large", f"The request body is over {max_body_bytes} bytes.")
                declared = request.headers.get("content-length", "")
                if declared.isdecimal() and int(declared) > max_body_bytes:
                    return too_large
                # Content-Length may be absent (chunked), so also count while reading.
                body = bytearray()
                async for chunk in request.stream():
                    body += chunk
                    if len(body) > max_body_bytes:
                        return too_large
                request._body = bytes(body)  # where Request.body() and json() look for it
                return await handle(request)

            return guarded

    return GuardedRoute


def create_app(service: ProfileQA, token: str | None = None, max_body_bytes: int = 10_000_000) -> FastAPI:
    """Serves ``service``, which is closed when the application shuts down.

    With ``token``, every ``/v1`` route requires ``Authorization: Bearer <token>``.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            # close waits for queued builds, so keep it off the event loop.
            await run_in_threadpool(service.close)

    app = FastAPI(title="HippoRAG profiles", lifespan=lifespan)
    router = APIRouter(prefix="/v1/{namespace}/{profile_id}",
                       route_class=_guarded_route(token, max_body_bytes))
    Key = Annotated[ProfileKey, Depends(_key)]

    @app.exception_handler(ProfileNotIndexed)
    def not_indexed(request: Request, exc: ProfileNotIndexed):
        return _error(404, "not_indexed", "The profile has no index that can be queried; sync it first.")

    @app.exception_handler(ProfileBusy)
    def busy(request: Request, exc: ProfileBusy):
        return _error(409, "building", "The profile is already being built or dropped.")

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, exc: RequestValidationError):
        # FastAPI's default also returns each rejected input, which can be document text.
        errors = [{name: error[name] for name in ("type", "loc", "msg")} for error in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    def query(key: ProfileKey, run):
        try:
            return run()
        except ProfileNotIndexed:
            raise
        except Exception:
            logger.exception("Query of profile %s/%s failed", key.namespace, key.profile_id)
            return _error(502, "model_error", "The model call failed; the server log has the details.")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @router.get("")
    def status(key: Key) -> ProfileStatus:
        return service.status(key)

    @router.put("", status_code=202)
    def sync(key: Key, body: SyncRequest) -> ProfileStatus:
        return service.sync(key, body.documents)

    @router.delete("", status_code=204)
    def drop(key: Key):
        service.drop(key)
        return Response(status_code=204)

    @router.post("/evidence", response_model=Evidence)
    def evidence(key: Key, body: EvidenceRequest):
        return query(key, lambda: service.evidence(key, body.question, top_k=body.top_k))

    @router.post("/ask", response_model=Answer)
    def ask(key: Key, body: AskRequest):
        return query(key, lambda: service.ask(key, body.question, history=body.history, top_k=body.top_k))

    app.include_router(router)
    return app


def make_factory(llm_name: str, embedding_name: str) -> Callable[[Path], HippoRAG]:
    """The ProfileStore factory: the given models, except for a live version built with others."""

    def factory(path: Path) -> HippoRAG:
        models = {"llm": llm_name, "embedding": embedding_name}
        try:
            current = json.loads((path.parent / "current.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            current = None
        # A live version only answers with the models that built it (see ProfileStore).
        if current and path.name == f"v{current['version']}":
            models = current["models"]
        return HippoRAG(global_config=BaseConfig(
            save_dir=str(path), llm_name=models["llm"], embedding_model_name=models["embedding"],
            vector_store_type="parquet",
        ))

    return factory


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _load_config(parser: argparse.ArgumentParser, path: Path) -> PagesConfig:
    """The config file, or an exit naming what is wrong with it."""
    try:
        return PagesConfig.load(path)
    except ValidationError as exc:
        # Leave out the rejected values: one may be a key pasted where a variable name belongs.
        problems = "; ".join(f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors())
        parser.error(f"invalid config {path}: {problems}")
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read config {path}: {exc}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="hipporag-profiles",
        description=f"Serve profile Q&A over HTTP. Set {TOKEN_ENV} to require a bearer token.",
    )
    parser.add_argument("--root", required=True, type=Path, help="Directory holding the profile indexes.")
    parser.add_argument("--host", default="127.0.0.1", help=f"A host other than loopback requires {TOKEN_ENV}.")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--config", type=Path,
                        help="Pages config whose 'models' section picks the models; indexes go to a "
                             "models-<id> folder under --root.")
    parser.add_argument("--llm_name", help="Default: gpt-4o-mini. Not with --config.")
    parser.add_argument("--embedding_name", help="Default: text-embedding-3-small. Not with --config.")
    args = parser.parse_args(argv)
    token = os.environ.get(TOKEN_ENV) or None
    if token is None and not _is_loopback(args.host):
        parser.error(f"--host {args.host!r} is not a loopback address; set {TOKEN_ENV} to serve it.")
    if args.config is not None and (args.llm_name is not None or args.embedding_name is not None):
        parser.error("--config cannot be combined with --llm_name or --embedding_name.")
    config = None if args.config is None else _load_config(parser, args.config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if config is not None:
        store = config.models.open_store(args.root)
    else:
        llm_name = "gpt-4o-mini" if args.llm_name is None else args.llm_name
        embedding_name = "text-embedding-3-small" if args.embedding_name is None else args.embedding_name
        store = ProfileStore(args.root, make_factory(llm_name, embedding_name))
    service = ProfileQA(store)
    # One worker: a ProfileStore owns its root, and queued builds live in this process.
    uvicorn.run(create_app(service, token), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
