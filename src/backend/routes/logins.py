"""`/api/logins`: signing in to everything that needs a login (contract sign-in). Host access only.

- Relays genai-host's `/logins` routes (`lib.model_access.genai_host`); its refusals keep their status
- An answered value is a secret: no refusal of this router quotes a request
- A sign-out of a login shared between hosts is recorded as one (`lib.machine_sync.login_sync.signing_out`)
"""

from collections.abc import Callable, Coroutine
from contextlib import nullcontext

from anyio import from_thread
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field

from backend.http_plumbing import http_errors
from backend.identity import host_access_only
from lib.machine_sync import login_sync
from lib.model_access import genai_host
from lib.model_access.genai_host import Login, LoginMethod, SignInFlow
from lib.storage.postgres_pool import get_postgres_pool

_SHARED_KIND = "provider"


class _UnquotedRoute(APIRoute):
    """Refuses a malformed request without FastAPI's echo of what was sent."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[None, None, Response]]:
        handle = super().get_route_handler()

        async def handle_unquoted(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError:
                raise HTTPException(status_code=422, detail="The request does not have the expected fields") from None

        return handle_unquoted


router = APIRouter(
    prefix="/api/logins", tags=["logins"], dependencies=[host_access_only("logins")], route_class=_UnquotedRoute
)


class SignInRequest(BaseModel):
    login: str
    method: LoginMethod


class SignInAnswer(BaseModel):
    question: str
    value: str = Field(repr=False)


class SignOutRequest(BaseModel):
    login: str


@router.get("", response_model_exclude_unset=True)
async def get_logins(kind: str | None = None) -> list[Login]:
    return await genai_host.list_logins(kind)


@router.post("/sign-in", response_model_exclude_unset=True)
async def post_sign_in(body: SignInRequest) -> SignInFlow:
    return await genai_host.start_login_flow(body.login, body.method)


@router.get("/sign-in/{flow}", response_model_exclude_unset=True)
async def get_sign_in(flow: str) -> SignInFlow:
    return await genai_host.login_flow(flow)


@router.post("/sign-in/{flow}/answer", response_model_exclude_unset=True)
async def post_sign_in_answer(flow: str, body: SignInAnswer) -> SignInFlow:
    return await genai_host.answer_login_flow(flow, body.question, body.value)


@router.delete("/sign-in/{flow}", status_code=204)
async def delete_sign_in(flow: str) -> None:
    await genai_host.cancel_login_flow(flow)


@router.post("/sign-out", status_code=204)
def post_sign_out(body: SignOutRequest) -> None:
    kind, _, name = body.login.partition(":")
    is_shared = kind == _SHARED_KIND and name in login_sync.PROVIDERS
    recording = login_sync.signing_out(get_postgres_pool(), name) if is_shared else nullcontext()
    with http_errors((login_sync.LoginsUnreadable, 503, None)), recording:
        from_thread.run(genai_host.sign_out, body.login)
