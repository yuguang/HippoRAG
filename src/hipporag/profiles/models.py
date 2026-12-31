from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,79}$"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class ProfileKey(_Frozen):
    namespace: str = Field(pattern=_NAME_PATTERN)
    profile_id: str = Field(pattern=_NAME_PATTERN)


class Document(_Frozen):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = {}


class Passage(_Frozen):
    ids: list[str]  # every document id sharing this text
    text: str
    rank: int  # from 1
    metadata: dict[str, Any] = {}  # of the first id


class Evidence(_Frozen):
    passages: list[Passage]
    mode: Literal["graph", "dense"]
    version: int


class Answer(_Frozen):
    text: str
    cited: list[str]
    evidence: Evidence


class Usage(_Frozen):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ProfileStatus(_Frozen):
    state: Literal["missing", "building", "ready", "failed"]
    version: int | None = None
    documents: int = 0
    digest: str | None = None
    error: str | None = None
    usage: Usage = Usage()  # LLM use of the last build


class ProfileNotIndexed(LookupError):
    """The profile has no index that can be queried."""


class ProfileBusy(RuntimeError):
    """The profile is already being built or dropped."""
