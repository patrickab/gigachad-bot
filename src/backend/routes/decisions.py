"""`/api/decisions/*`: decisions taken for the owner, for every login with host access."""

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.identity import host_access_only
from backend.routes.factory import factory_result
from lib.threads import decisions
from lib.threads.decisions import DecidedEntry, OverruleRequest

router = APIRouter(prefix="/api/decisions", tags=["decisions"], dependencies=[host_access_only("decisions")])


class DecidedList(BaseModel):
    entries: list[DecidedEntry]


@contextmanager
def decision_errors() -> Iterator[None]:
    try:
        yield
    except decisions.DecisionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except decisions.DecisionAlreadySettled as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/decided", response_model=DecidedList)
async def list_decided(origin: str) -> DecidedList:
    return DecidedList(entries=await factory_result(decisions.decided_entries(origin)))


@router.post("/decided/overrule", response_model=DecidedEntry)
async def overrule_decision(request: OverruleRequest) -> DecidedEntry:
    with decision_errors():
        return await factory_result(decisions.overrule(request))
