"""`/api/machines`: the machines whose compute agents may use (`lib.machine_sync.machines`), for the settings. Host access only."""

import asyncio

from fastapi import APIRouter, HTTPException, Response

from backend.http_plumbing import http_errors
from backend.identity import host_access_only
from lib.machine_sync import login_sync, machines
from lib.machine_sync.machines import HostChoice, Machine, MachinesFileInvalid, MachineStatus
from lib.storage.postgres_pool import get_postgres_pool

router = APIRouter(prefix="/api/machines", tags=["machines"], dependencies=[host_access_only("managing machines")])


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
    """Ask every machine now, which takes seconds when one does not answer."""
    with http_errors((MachinesFileInvalid, 409, None)):
        listed = await machines.known_machines()
    return await machines.machine_statuses(listed)


@router.get("/hosts")
async def get_hosts() -> list[HostChoice]:
    """The hosts the composer offers, each asked now whether gigachad answers there."""
    with http_errors((MachinesFileInvalid, 409, None)):
        return await machines.host_choices()


@router.post("/logins")
def post_logins(held: dict[str, login_sync.HeldLogin], response: Response) -> dict[str, login_sync.NewerLogin]:
    """Answer another host of the owner with the logins this one has newer (`lib.machine_sync.login_sync`). Holds secrets."""
    response.headers["Cache-Control"] = "no-store"
    with http_errors((login_sync.LoginsUnreadable, 503, None)):
        return login_sync.newer_than(get_postgres_pool(), held)
