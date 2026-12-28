"""Who sent a request: the login Tailscale Serve names in its headers, or the local development login.

A login needs host access or a place in `GIGACHAD_ALLOWED_LOGINS`. The headers can be trusted only behind Serve, which replaces
those a client sends, and after the check of the `Host` header.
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

# Granted in the tailnet policy file: its holder acts as the host's own user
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
    """The login of local requests, None outside a development checkout."""
    return os.environ.get("GIGACHAD_DEV_USER") if is_development() else None


def request_login(tailscale_login: str | None, host: str | None) -> str | None:
    """The Tailscale login, else the development login when the `Host` header names localhost."""
    if tailscale_login:
        return tailscale_login
    # The development login needs no proof: a foreign name that resolves to loopback (DNS rebinding) must not get it
    return development_login() if is_loopback_url(f"//{host}") else None


def is_host_capability_granted(capabilities_header: str | None) -> bool:
    """Whether the header's JSON grants `HOST_CAPABILITY`; a malformed one does not."""
    if not capabilities_header:
        return False
    try:
        capabilities = json.loads(capabilities_header)
    except ValueError:
        return False
    return isinstance(capabilities, dict) and HOST_CAPABILITY in capabilities


def has_host_access(login: str, capabilities_header: str | None) -> bool:
    """Whether the login acts as the host user: the development login always, others when granted."""
    return login == development_login() or is_host_capability_granted(capabilities_header)


def get_request_identity(
    tailscale_login: str | None = Header(default=None, alias="Tailscale-User-Login"),
    capabilities_header: str | None = Header(default=None, alias=CAPABILITIES_HEADER),
    device_id: str | None = Header(default=None, alias="X-Device-Id"),
    host: Annotated[str | None, Header(include_in_schema=False)] = None,
) -> RequestIdentity:
    """The user behind a request; 401 without a login, 403 when the login is not approved."""
    login = request_login(tailscale_login, host)
    if not login:
        raise HTTPException(status_code=401, detail="Tailscale identity is required")
    is_host = has_host_access(login, capabilities_header)
    if not is_host and login.lower() not in allowed_logins():
        raise HTTPException(status_code=403, detail=LOGIN_NOT_APPROVED)
    # Optional, since EventSource cannot send headers: it only labels writes and grants nothing
    try:
        parsed_device_id = UUID(device_id) if device_id else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="X-Device-Id must be a UUID") from exc

    user_id = resolve_user(get_postgres_pool(), login, parsed_device_id)
    return RequestIdentity(
        user_id=user_id, login=login, device_id=parsed_device_id, has_host_access=is_host
    )


def host_denied(feature: str) -> str:
    return f"{feature} is limited to logins granted {HOST_CAPABILITY}"


def host_access_only(feature: str) -> DependsMarker:
    """Route dependency that answers 403 to a login without host access and to a request a page of another site sent."""

    def require_host_access(connection: HTTPConnection, identity: RequestIdentity = Depends(get_request_identity)) -> None:
        if not identity.has_host_access:
            raise HTTPException(status_code=403, detail=host_denied(feature))
        if is_sent_by_another_site(connection):
            raise HTTPException(status_code=403, detail=CROSS_SITE_REFUSED)

    return Depends(require_host_access)
