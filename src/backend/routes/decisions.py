"""`/api/decisions/*`: decision asks and "Decided for you" entries for logins with host access (contract decision-asks-api).

- Thin HTTP layer over `lib.threads.decision_asks`, which owns validation, the store and delivery
- Unknown id 404, an ask answered or an entry overruled twice 409, an answer index out of range 422
- Routes reading `decisions.list` (`GET /decided?origin=`, overrules of `factory:` entries) answer the factory's
  refusals as `/api/factory` does (`routes.factory.factory_result`); genai-host's failures escape to `UPSTREAM_ERRORS`

Host-wide state reached by every host login: `host_access_only`, like `/api/factory`.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.identity import host_access_only
from backend.routes.factory import factory_result
from lib.threads import decision_asks
from lib.threads.decision_asks import AnswerRequest, Ask, DecidedEntry, NewAsk, NewDecided, OverruleRequest

router = APIRouter(prefix="/api/decisions", tags=["decisions"], dependencies=[host_access_only("decisions")])


class AskList(BaseModel):
    asks: list[Ask]


class DecidedList(BaseModel):
    entries: list[DecidedEntry]


@contextmanager
def decision_errors() -> Iterator[None]:
    """The lib's refusals as HTTP: unknown id 404, settled already 409, an answer that does not fit 422."""
    try:
        yield
    except decision_asks.DecisionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except decision_asks.DecisionAlreadySettled as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except decision_asks.InvalidAnswer as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/asks", status_code=201, response_model=Ask)
def create_ask(request: NewAsk) -> Ask:
    return decision_asks.create_ask(request)


@router.get("/asks", response_model=AskList)
def list_open_asks() -> AskList:
    return AskList(asks=decision_asks.open_asks())


@router.get("/asks/{ask_id}", response_model=Ask)
def read_ask(ask_id: str) -> Ask:
    with decision_errors():
        return decision_asks.get_ask(ask_id)


@router.post("/asks/{ask_id}/answer", response_model=Ask)
async def answer_ask(ask_id: str, answer: AnswerRequest) -> Ask:
    with decision_errors():
        return await decision_asks.answer_ask(ask_id, answer)


@router.post("/decided", status_code=201, response_model=DecidedEntry)
def record_decision(request: NewDecided) -> DecidedEntry:
    return decision_asks.record_decision(request)


@router.get("/decided", response_model=DecidedList)
async def list_decided(origin: str | None = None) -> DecidedList:
    return DecidedList(entries=await factory_result(decision_asks.decided_entries(origin)))


@router.post("/decided/overrule", response_model=DecidedEntry)
async def overrule_decision(request: OverruleRequest) -> DecidedEntry:
    with decision_errors():
        return await factory_result(decision_asks.overrule(request))
