"""The repo-map explorer inside the app: a read-only proxy to the machine's explorer service (`repo-map-explorer.service`).

- Served by the backend, so the page opens wherever the app does; its own port is loopback only
- It lists every mapped repository of the host with its path: `host_access_only`
- The page requests everything relative to itself: its address must end with the `/` after `explorer`
- A revisioned document keeps the explorer's ETag, so a poll of an unchanged map costs it no document (304).
  The ETag goes out weak: `TransferMiddleware` then still gzips the body
- Unreachable is 503, the explorer's own refusals keep their status; both as plain text, which the page shows as it is
"""

from fastapi import APIRouter, Request, Response
from fastapi.responses import PlainTextResponse

from backend.identity import host_access_only
from lib.foundation.addresses import address
from lib.foundation.upstream import UpstreamClient, UpstreamRequestFailed, UpstreamUnavailable

explorer = UpstreamClient(
    env="REPO_MAP_EXPLORER_URL", default=address("shared", "repoMapExplorer").url, label="repo-map explorer", timeout=60.0,
)

router = APIRouter(prefix="/api/repo-map", tags=["repo-map"], dependencies=[host_access_only("the repo map")])


@router.get("/explorer/{path:path}", include_in_schema=False)
async def read_explorer(path: str, request: Request) -> Response:
    """The explorer's page, one of its assets or one of its documents."""
    held = request.headers.get("if-none-match")
    # The explorer compares its own strong ETag, without the weak mark added below
    revalidation = {"if-none-match": held.removeprefix("W/")} if held else None
    try:
        answer = await explorer.send("GET", f"/{path}", params=dict(request.query_params), headers=revalidation)
    except UpstreamRequestFailed as exc:
        return PlainTextResponse(str(exc), status_code=exc.status)
    except UpstreamUnavailable as exc:
        return PlainTextResponse(str(exc), status_code=503)
    headers = {"content-type": answer.headers.get("content-type", "text/plain")}
    if etag := answer.headers.get("etag"):
        headers["etag"] = f"W/{etag}"
    return Response(content=answer.content, status_code=answer.status_code, headers=headers)
