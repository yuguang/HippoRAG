"""Which model does each job of a profile index, from the ``models`` section of the pages config.

The extraction and embedding models decide what an index holds, so each combination of their settings
gets its own store folder. The filter and answer models only read an index and can be swapped freely.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..HippoRAG import HippoRAG
from ..llm import _get_llm_class, find_gateway
from ..utils.config_utils import BaseConfig
from .store import ProfileStore

_ENV_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"
_INDEX_SETTINGS = {
    "extraction": {"name", "base_url", "temperature", "ner_max_tokens", "triple_max_tokens", "response_format"},
    "embedding": {"name", "provider", "base_url", "max_seq_len"},
}


class _Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    @field_validator("base_url", check_fields=False)
    @classmethod
    def _plain_url(cls, url: str | None) -> str | None:
        """The address is written to disk with the index, so it must not be able to carry a key."""
        if url is None:
            return None
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL.")
        if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
            raise ValueError("base_url must not contain credentials, a query or a fragment.")
        return url

    @model_validator(mode="after")
    def _valid_for_base_config(self):
        BaseConfig(**self._config_fields())  # its ValueError becomes a ValidationError
        return self

    def _config_fields(self) -> dict[str, Any]:
        """These settings as BaseConfig keyword arguments."""
        raise NotImplementedError


class LLMSettings(_Settings):
    name: str = Field(default="gpt-4o-mini", min_length=1)
    base_url: str | None = None
    api_key_env: str | None = Field(default=None, pattern=_ENV_PATTERN)
    # Validating the default makes it 0.0, so that a written-out 0 gives the same index_id.
    temperature: float | None = Field(default=0, validate_default=True)
    max_tokens: int = 2048  # answer length; the filter keeps its fixed 512
    supports_max_completion_tokens: bool | None = None

    def _config_fields(self) -> dict[str, Any]:
        return {
            "llm_name": self.name,
            "llm_base_url": self.base_url,
            "llm_api_key_env": self.api_key_env,
            "temperature": self.temperature,
            "max_new_tokens": self.max_tokens,
            "llm_supports_max_completion_tokens": self.supports_max_completion_tokens,
        }


class ExtractionSettings(LLMSettings):
    ner_max_tokens: int = 2048
    triple_max_tokens: int = 4096
    response_format: dict[str, Any] | None = None

    def _config_fields(self) -> dict[str, Any]:
        return {
            **super()._config_fields(),
            "openie_ner_max_tokens": self.ner_max_tokens,
            "openie_triple_max_tokens": self.triple_max_tokens,
            "response_format": self.response_format,
        }


class EmbeddingSettings(_Settings):
    name: str = Field(default="text-embedding-3-small", min_length=1)
    provider: str | None = None  # the values BaseConfig accepts
    base_url: str | None = None
    api_key_env: str | None = Field(default=None, pattern=_ENV_PATTERN)
    batch_size: int = 16
    max_seq_len: int = Field(default=2048, ge=1)

    def _config_fields(self) -> dict[str, Any]:
        return {
            "embedding_model_name": self.name,
            "embedding_provider": self.provider,
            "embedding_base_url": self.base_url,
            "embedding_api_key_env": self.api_key_env,
            "embedding_batch_size": self.batch_size,
            "embedding_max_seq_len": self.max_seq_len,
        }


class ModelsConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    extraction: ExtractionSettings = ExtractionSettings()
    filter: LLMSettings | None = None  # None = the extraction model
    answer: LLMSettings | None = None  # None = the extraction model
    embedding: EmbeddingSettings = EmbeddingSettings()

    def index_id(self) -> str:
        """Names the store folder: it changes exactly when a setting that shapes the index does."""
        payload = json.dumps(self._index_settings(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def open_store(self, root: Path, max_open: int = 4) -> ProfileStore:
        """A store on ``<root>/models-<index_id>/`` whose instances use these models."""
        folder = Path(root) / f"models-{self.index_id()}"
        store = ProfileStore(folder, lambda path: _ModelHippoRAG(self, path), max_open=max_open)
        try:
            temporary = folder / "models.json.tmp"
            temporary.write_text(json.dumps(self._index_settings(), sort_keys=True, indent=2), encoding="utf-8")
            os.replace(temporary, folder / "models.json")
        except BaseException:
            store.close()
            raise
        return store

    def _index_settings(self) -> dict[str, Any]:
        return {section: getattr(self, section).model_dump(include=fields)
                for section, fields in _INDEX_SETTINGS.items()}


class _ModelHippoRAG(HippoRAG):
    """HippoRAG built from the extraction and embedding settings, with its own filter and answer LLMs."""

    def __init__(self, models: ModelsConfig, save_dir: Path):
        self._extra_llms = []  # set first: the base constructor calls close() when it fails
        self._key_envs = _key_envs(models)
        common = {"save_dir": str(save_dir), "vector_store_type": "parquet"}
        try:
            super().__init__(global_config=BaseConfig(
                **common, **models.extraction._config_fields(), **models.embedding._config_fields()))
            # Both use the same save_dir, so their caches are deleted with the profile version.
            if models.filter is not None:
                self.rerank_filter.llm_infer_fn = self._extra_llm(common, models.filter).infer
            if models.answer is not None:
                self.qa_llm = self._extra_llm(common, models.answer)
        except BaseException:
            self.close()
            raise

    def _extra_llm(self, common: dict[str, Any], settings: LLMSettings):
        llm = _get_llm_class(BaseConfig(**common, **settings._config_fields()))
        self._extra_llms.append(llm)
        return llm

    def index(self, docs):
        """As HippoRAG.index, but no error carries a key: ProfileStore saves the message to disk."""
        try:
            return super().index(docs)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            keys = [key for name in self._key_envs if (key := os.environ.get(name))]
            if not any(key in message for key in keys):
                raise
            for key in keys:
                message = message.replace(key, "***")
            raise RuntimeError(message) from None

    def close(self) -> None:
        try:
            super().close()
        finally:
            while self._extra_llms:
                self._extra_llms.pop().close()


def _key_envs(models: ModelsConfig) -> set[str]:
    """The environment variables whose values these models may send as credentials."""
    names = {"OPENAI_API_KEY", "AWS_BEARER_TOKEN_BEDROCK", models.embedding.api_key_env}
    for settings in (models.extraction, models.filter, models.answer):
        if settings is not None:
            gateway = find_gateway(settings.name)
            names |= {settings.api_key_env, gateway.api_key_env if gateway else None}
    return names - {None}
