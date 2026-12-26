"""Trusted Tailnet identity and browser-device registration.

- Tailscale Serve injects `Tailscale-User-Login` and, for granted users, `Tailscale-App-Capabilities` (`--accept-app-caps`)
- Serve strips client-sent copies of both, and the backend listens on loopback only, so neither can be forged from the tailnet.
  A web page that reaches the loopback port under a name of its own could forge them: `backend.websocket_origin` refuses its
  requests by their `Host` before they get here
- Development has no Serve: a request without a login acts as `GIGACHAD_DEV_USER`, but only when its `Host` names localhost
- Being in the tailnet is not enough: a login needs host access or a place in `GIGACHAD_ALLOWED_LOGINS`, else it is refused
  before it gets a user
- The identity comes from the network, not a cookie: any page the user opens carries it. The app refuses untrusted origins for
  every route (`backend.websocket_origin`), `host_access_only` also requests without `Origin` that another site sent
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Annotated
from uuid import UUID

from fastapi import Depends, Header, HTTPException
from fastapi.params import Depends as DependsMarker
from starlette.requests import HTTPConnection

from backend.websocket_origin import CROSS_SITE_REFUSED, is_loopback_url, is_sent_by_another_site
from config import allowed_logins, is_development
from lib.storage.identity_store import resolve_user
from lib.storage.postgres_pool import get_postgres_pool

# Granted in the tailnet policy file: the holder acts as the host user (Pi sessions, Neovim, every file outside the mounts).
HOST_CAPABILITY = "gigachad.local/cap/host"
CAPABILITIES_HEADER = "Tailscale-App-Capabilities"
LOGIN_NOT_APPROVED = "This login is not approved for gigachad: its owner has to add it to GIGACHAD_ALLOWED_LOGINS"


@dataclass(frozen=True)
class RequestIdentity:
    user_id: UUID
    login: str
    device_id: UUID | None
    has_host_access: bool = False


def development_login() -> str | None:
    """The login of local requests (`request_login`), None outside a development checkout."""
    return os.environ.get("GIGACHAD_DEV_USER") if is_development() else None


def request_login(tailscale_login: str | None, host: str | None) -> str | None:
    """The Tailscale login, else the development login when the `Host` header names localhost.

    The development login needs no proof, so a foreign name that resolves to loopback (DNS rebinding) must not get it.
    """
    if tailscale_login:
        return tailscale_login
    return development_login() if is_loopback_url(f"//{host}") else None


def is_host_capability_granted(capabilities_header: str | None) -> bool:
    """Whether Serve's `Tailscale-App-Capabilities` JSON grants `HOST_CAPABILITY`, malformed counts as not granted."""
    if not capabilities_header:
        return False
    try:
        capabilities = json.loads(capabilities_header)
    except ValueError:
        return False
    return isinstance(capabilities, dict) and HOST_CAPABILITY in capabilities


def has_host_access(login: str, capabilities_header: str | None) -> bool:
    """The local dev login always acts as the host user, tailnet logins only with the granted capability."""
    return login == development_login() or is_host_capability_granted(capabilities_header)


def get_request_identity(
    tailscale_login: str | None = Header(default=None, alias="Tailscale-User-Login"),
    capabilities_header: str | None = Header(default=None, alias=CAPABILITIES_HEADER),
    device_id: str | None = Header(default=None, alias="X-Device-Id"),
    host: Annotated[str | None, Header(include_in_schema=False)] = None,
) -> RequestIdentity:
    """Resolve the request's login (`request_login`) to one database user."""
    login = request_login(tailscale_login, host)
    if not login:
        raise HTTPException(status_code=401, detail="Tailscale identity is required")
    is_host = has_host_access(login, capabilities_header)
    if not is_host and login.lower() not in allowed_logins():
        raise HTTPException(status_code=403, detail=LOGIN_NOT_APPROVED)
    # EventSource cannot send headers, so a device id is optional: it only labels
    # writes for echo suppression, never grants access.
    try:
        parsed_device_id = UUID(device_id) if device_id else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="X-Device-Id must be a UUID") from exc

    user_id = resolve_user(get_postgres_pool(), login, parsed_device_id)
    return RequestIdentity(
        user_id=user_id, login=login, device_id=parsed_device_id, has_host_access=is_host
    )


def host_denied(feature: str) -> str:
    """The refusal message for *feature* when the login lacks `HOST_CAPABILITY`."""
    return f"{feature} is limited to logins granted {HOST_CAPABILITY}"


def host_access_only(feature: str) -> DependsMarker:
    """Router dependency for features that act on the machine owner's host: refuses logins without the host capability and
    requests without `Origin` that a page of another site sent (the app itself refuses untrusted origins)."""

    def require_host_access(connection: HTTPConnection, identity: RequestIdentity = Depends(get_request_identity)) -> None:
        if not identity.has_host_access:
            raise HTTPException(status_code=403, detail=host_denied(feature))
        if is_sent_by_another_site(connection):
            raise HTTPException(status_code=403, detail=CROSS_SITE_REFUSED)

    return Depends(require_host_access)
