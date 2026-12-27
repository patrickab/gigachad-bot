"""Stores what the page measured, in the performance records of the machine.

- The last guard that no user text gets into a record: a body with anything outside the areas, patterns and limits below is
  refused whole, and nothing of it is written
- Strict: no value is converted, so a string never passes as a number
- A record's trace is the one it brings, never the one of the sending request
- Works with `lib.foundation.perf`; `lib/client/api/perf.ts` of the frontend sends the batches
"""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

from backend.http_plumbing import UnquotedRoute
from backend.identity import get_request_identity
from lib.foundation.perf import record

router = APIRouter(
    prefix="/api/perf", tags=["perf"], dependencies=[Depends(get_request_identity)], route_class=UnquotedRoute
)

MAX_RECORDS = 200
MAX_AGE_MS = 24 * 60 * 60 * 1000
MAX_DETAIL_KEYS = 16
# The largest integer a browser counts exactly; a larger one would not fit the records' integer columns.
MAX_COUNT = 2**53 - 1
# `record` leaves an invalid trace out, while None would take the one of the sending request.
NO_TRACE = ""

Area = Literal[
    "browser.interaction",
    "browser.long_frame",
    "browser.frames",
    "browser.slow_input",
    "browser.memory",
    "browser.socket",
]
Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")]
Trace = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{8,64}$")]
DetailKey = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
DetailText = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.$+-]{1,80}$")]
DetailValue = bool | int | FiniteFloat | DetailText


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class PageRecord(_Strict):
    age_ms: float = Field(ge=0, le=MAX_AGE_MS)
    area: Area
    name: Name
    ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    bytes: int | None = Field(default=None, ge=0, le=MAX_COUNT)
    count: int = Field(default=1, ge=1, le=MAX_COUNT)
    trace: Trace | None = None
    detail: dict[DetailKey, DetailValue] = Field(default_factory=dict, max_length=MAX_DETAIL_KEYS)


class PageRecords(_Strict):
    is_agent: bool
    records: list[PageRecord] = Field(min_length=1, max_length=MAX_RECORDS)


@router.post("/records", status_code=status.HTTP_204_NO_CONTENT)
async def post_records(batch: PageRecords) -> None:
    """Record a page's batch; when each event ended is told by its age, so that a wrong clock of the device does no harm."""
    received_at = datetime.now(UTC)
    for page_record in batch.records:
        record(
            page_record.area,
            page_record.name,
            ms=page_record.ms,
            bytes=page_record.bytes,
            count=page_record.count,
            trace=page_record.trace or NO_TRACE,
            at=received_at - timedelta(milliseconds=page_record.age_ms),
            detail=page_record.detail,
            is_agent=batch.is_agent,
        )
