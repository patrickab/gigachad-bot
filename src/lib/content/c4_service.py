"""Client for the local diagram service (`src/c4`), which parses, lays out and edits LikeC4 architecture sources."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from lib.content.architecture_workspace import ArchitectureError
from lib.foundation.addresses import address
from lib.foundation.upstream import UpstreamClient, UpstreamRequestFailed, UpstreamUnavailable

# A batch of many operations is parsed again after each one, hence the long read timeout.
_client = UpstreamClient(
    env="C4_SERVICE_URL",
    default=address("development", "c4").url,
    label="architecture service",
    timeout=httpx.Timeout(60.0, connect=2.0),
)


class C4ServiceUnavailable(RuntimeError):
    """The C4 service is not running or failed internally."""


class C4Error(BaseModel):
    """A LikeC4 parse error, *line* zero-based."""

    message: str
    file: str
    line: int


class C4Model(BaseModel):
    """The model as the UI draws it; all but its parse errors passes through to the browser as is."""

    model_config = ConfigDict(extra="allow")

    errors: list[C4Error]


class RenderResult(BaseModel):
    model: C4Model
    snapshots: dict[str, str]


class ApplyResult(RenderResult):
    sources: dict[str, str]
    # One entry per operation: the id of the element or the path of the file it created.
    created: list[str | None]


async def _post[Result](path: str, payload: dict[str, Any], result: type[Result]) -> Result:
    try:
        return await _client.request("POST", path, result, json=payload)
    except UpstreamUnavailable as exc:
        raise C4ServiceUnavailable("Architecture service is unavailable") from exc
    except UpstreamRequestFailed as exc:
        if exc.status == 422:
            raise ArchitectureError(str(exc)) from exc
        raise C4ServiceUnavailable(f"Architecture service failed with HTTP {exc.status}") from exc


async def render(sources: dict[str, str], snapshots: dict[str, str]) -> RenderResult:
    """The laid-out model with the saved layouts in *snapshots* applied, and every layout the workspace should now hold."""
    return await _post("/model", {"sources": sources, "snapshots": snapshots}, RenderResult)


async def apply_operations(
    sources: dict[str, str], snapshots: dict[str, str], ops: list[dict[str, Any]], home: str | None,
) -> ApplyResult:
    """Apply *ops* in order, new top-level elements into the source file *home*.

    The result holds all sources and all saved layouts the workspace should have now, not only the changed ones.
    """
    return await _post("/apply", {"sources": sources, "snapshots": snapshots, "ops": ops, "home": home}, ApplyResult)
