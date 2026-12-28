"""The repo-map explorer inside the app: a read-only proxy to the machine's explorer service.

The page loads everything relative to itself, so its address must end with the `/` after `explorer`.
"""

from fastapi import APIRouter, Request, Response
from fastapi.responses import PlainTextResponse

from backend.identity import host_access_only
from lib.foundation.addresses import address
from lib.foundation.upstream import UpstreamClient, UpstreamRequestFailed, UpstreamUnavailable

explorer = UpstreamClient(
    env="REPO_MAP_EXPLORER_URL", default=address("shared", "repoMapExplorer").url, label="repo-map explorer", timeout=60.0,
)

# The explorer lists every mapped repository of the host with its path
router = APIRouter(prefix="/api/repo-map", tags=["repo-map"], dependencies=[host_access_only("the repo map")])


@router.get("/explorer/{path:path}", include_in_schema=False)
async def read_explorer(path: str, request: Request) -> Response:
    """The explorer's answer, a refusal with its status and message as plain text. 503 when it cannot be reached."""
    held = request.headers.get("if-none-match")
    # The explorer knows its ETag only without the weak mark added below
    revalidation = {"if-none-match": held.removeprefix("W/")} if held else None
    try:
        answer = await explorer.send("GET", f"/{path}", params=dict(request.query_params), headers=revalidation)
    except UpstreamRequestFailed as exc:
        return PlainTextResponse(str(exc), status_code=exc.status)
    except UpstreamUnavailable as exc:
        return PlainTextResponse(str(exc), status_code=503)
    headers = {"content-type": answer.headers.get("content-type", "text/plain")}
    # `TransferMiddleware` does not compress a body with a strong ETag
    if etag := answer.headers.get("etag"):
        headers["etag"] = f"W/{etag}"
    return Response(content=answer.content, status_code=answer.status_code, headers=headers)
