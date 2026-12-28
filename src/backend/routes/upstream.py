"""The HTTP answers for failures of services behind the backend, as exception handlers for its apps."""

from fastapi import Request
from fastapi.responses import JSONResponse

from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.previews.preview_runtime import PreviewError


async def _upstream_error(_request: Request, exc: Exception) -> JSONResponse:
    """503 when the service or preview is unreachable, 502 for an answer of unknown shape, else the service's own status."""
    status = exc.status if isinstance(exc, UpstreamRequestFailed) else 502 if isinstance(exc, UpstreamContractError) else 503
    return JSONResponse(status_code=status, content={"detail": str(exc)})


UPSTREAM_ERRORS = dict.fromkeys(
    (UpstreamUnavailable, UpstreamContractError, UpstreamRequestFailed, PreviewError), _upstream_error
)
