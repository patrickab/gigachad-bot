"""How failures behind a route reach the client: the `exception_handlers` of the apps, `UPSTREAM_ERRORS`.

- Routes let the `lib.foundation.upstream` failures and `PreviewError` escape; they are mapped here once, their text as `detail`
- A route that catches one of them itself bypasses this mapping
"""

from fastapi import Request
from fastapi.responses import JSONResponse

from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.previews.preview_runtime import PreviewError


async def _upstream_error(_request: Request, exc: Exception) -> JSONResponse:
    """The failure as HTTP: unreachable or no preview 503, unknown shape 502, refusal passed through."""
    status = exc.status if isinstance(exc, UpstreamRequestFailed) else 502 if isinstance(exc, UpstreamContractError) else 503
    return JSONResponse(status_code=status, content={"detail": str(exc)})


UPSTREAM_ERRORS = dict.fromkeys(
    (UpstreamUnavailable, UpstreamContractError, UpstreamRequestFailed, PreviewError), _upstream_error
)
