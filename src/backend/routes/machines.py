"""`/api/machines`: the user's machines and hosts for the UI, and what the hosts ask each other. Host access only."""

import asyncio

from fastapi import APIRouter, HTTPException, Response

from backend.http_plumbing import UnquotedRoute, http_errors
from backend.identity import host_access_only
from lib.machine_sync import claude_accounts, claude_api_keys, login_sync, machines, vault_access
from lib.machine_sync.machines import HostChoice, Machine, MachinesFileInvalid, MachineStatus
from lib.storage.postgres_pool import get_postgres_pool

router = APIRouter(
    prefix="/api/machines",
    tags=["machines"],
    dependencies=[host_access_only("managing machines")],
    route_class=UnquotedRoute,
)


@router.get("")
async def get_machines() -> list[Machine]:
    with http_errors((MachinesFileInvalid, 409, None)):
        return await machines.known_machines()


@router.put("")
async def put_machines(body: list[Machine]) -> list[Machine]:
    """Replace the whole list."""
    if len({machine.id for machine in body}) < len(body):
        raise HTTPException(status_code=409, detail="This machine is already in the list")
    await asyncio.to_thread(machines.save_machines, body)
    return body


@router.get("/status")
async def get_machine_statuses() -> list[MachineStatus]:
    """Ask every machine that has a task now, which takes seconds when one does not answer."""
    with http_errors((MachinesFileInvalid, 409, None)):
        listed = await machines.known_machines()
    return await machines.machine_statuses(listed)


@router.get("/hosts")
async def get_hosts() -> list[HostChoice]:
    """The hosts of the network, each asked now whether gigachad answers there."""
    with http_errors((MachinesFileInvalid, 409, None)):
        return await machines.host_choices()


@router.post("/logins")
def post_logins(held: dict[str, login_sync.HeldLogin], response: Response) -> dict[str, login_sync.NewerLogin]:
    """The logins this host has newer than the asking one. Holds secrets."""
    response.headers["Cache-Control"] = "no-store"
    with http_errors((login_sync.LoginsUnreadable, 503, None)):
        return login_sync.newer_than(get_postgres_pool(), held)


@router.post("/claude-api-keys")
def post_claude_api_keys(held: dict[str, claude_api_keys.HeldKey], response: Response) -> claude_api_keys.Exchange:
    """The Claude API keys this host has newer than the asking one, and their spending. Holds secrets."""
    response.headers["Cache-Control"] = "no-store"
    return claude_api_keys.newer_than(get_postgres_pool(), held)


@router.post("/vault-access")
def post_vault_access(held: list[vault_access.HeldEntry]) -> list[vault_access.StoredEntry]:
    """What agents may use of the vaults, as far as this host has it newer than the asking one."""
    return vault_access.newer_than(get_postgres_pool(), held)


@router.post("/claude-limit")
async def post_claude_limit() -> claude_api_keys.Finding | None:
    """Until when all Claude accounts are used up, checked now; null unless this host may switch them."""
    return await claude_accounts.look_for_other_host(get_postgres_pool())
