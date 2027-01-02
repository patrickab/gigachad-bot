"""The HTTP answers for failures of services behind the backend, as exception handlers for its apps."""

from fastapi import Request
from fastapi.responses import JSONResponse

from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.previews.preview_runtime import PreviewError


async def _upstream_error(_request: Request, exc: Exception) -> JSONResponse:
    """503 when the service or preview is unreachable, 502 for an answer of unknown shape, else the service's own status.

    A refusal that names its reason answers it as the `code` beside the message.
    """
    status = exc.status if isinstance(exc, UpstreamRequestFailed) else 502 if isinstance(exc, UpstreamContractError) else 503
    reason = exc.reason if isinstance(exc, UpstreamRequestFailed) else None
    detail = str(exc) if reason is None else {"code": reason, "message": str(exc)}
    return JSONResponse(status_code=status, content={"detail": detail})


UPSTREAM_ERRORS = dict.fromkeys(
    (UpstreamUnavailable, UpstreamContractError, UpstreamRequestFailed, PreviewError), _upstream_error
)
