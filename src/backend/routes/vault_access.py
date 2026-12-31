"""`/api/vault-access`: which secrets and passkeys of the owner's password managers agents may use. Host access only."""

from typing import Annotated

from fastapi import APIRouter
from pydantic import Field

from backend.http_plumbing import UnquotedRoute, http_errors
from backend.identity import host_access_only
from lib.foundation.upstream import ContractModel
from lib.machine_sync import vault_access
from lib.storage.postgres_pool import get_postgres_pool
from lib.threads.secret_allow_list import NAME_PATTERN
from lib.threads.thread_secrets import BITWARDEN_REFERENCE, ONE_PASSWORD_REFERENCE

router = APIRouter(
    prefix="/api/vault-access",
    tags=["vault-access"],
    dependencies=[host_access_only("managing what agents may use of the vaults")],
    route_class=UnquotedRoute,
)

_REFERENCE = f"^({BITWARDEN_REFERENCE.pattern}|{ONE_PASSWORD_REFERENCE.pattern})$"


class VaultAccessEntry(ContractModel):
    kind: vault_access.Kind
    name: str
    reference: str
    is_always_allowed: bool


class AllowedSecret(ContractModel):
    name: Annotated[str, Field(pattern=f"^{NAME_PATTERN.pattern}$")]
    reference: Annotated[str, Field(pattern=_REFERENCE)]


class PasskeyAccess(ContractModel):
    site: str
    is_always_allowed: bool


class VaultEntryKey(ContractModel):
    kind: vault_access.Kind
    name: str


@router.get("")
def get_vault_access() -> list[VaultAccessEntry]:
    return [VaultAccessEntry(**entry.model_dump()) for entry in vault_access.entries(get_postgres_pool())]


@router.put("/secrets", status_code=204)
def put_allowed_secret(body: AllowedSecret) -> None:
    """Let agents use a secret by name without asking, on every host."""
    entry = vault_access.VaultEntry(kind="secret", name=body.name, reference=body.reference, is_always_allowed=True)
    vault_access.save(get_postgres_pool(), entry)


@router.put("/passkeys", status_code=204)
def put_passkey_access(body: PasskeyAccess) -> None:
    """Choose whether agents ask before each use of a site's passkey."""
    with http_errors((vault_access.VaultEntryUnknown, 404, None)):
        vault_access.set_always_allowed(get_postgres_pool(), "passkey", body.site, body.is_always_allowed)


@router.post("/remove", status_code=204)
def remove_vault_access(body: VaultEntryKey) -> None:
    """Take an entry from agents on every host; the password manager keeps its item."""
    with http_errors((vault_access.VaultEntryUnknown, 404, None)):
        vault_access.remove(get_postgres_pool(), body.kind, body.name)
