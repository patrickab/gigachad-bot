"""The live stream that tells a user's devices which stored resources changed, so they fetch them again."""

from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

from fastapi import APIRouter, Depends, Query
from sse_starlette.sse import EventSourceResponse

from backend.http_plumbing import live_stream
from backend.identity import RequestIdentity, get_request_identity
from backend.sync import get_change_broker
from lib.storage.changes import EVENT_KEYS, head_cursor, latest_changes
from lib.storage.postgres_pool import get_postgres_pool

router = APIRouter(prefix="/api/sync", tags=["sync"])


def _event(payload: dict) -> dict[str, str]:
    return {"event": "change", "data": json.dumps({key: payload.get(key) for key in EVENT_KEYS}, default=str)}


@router.get("/stream")
async def stream_changes(
    since: int | None = Query(default=None, ge=0),
    identity: RequestIdentity = Depends(get_request_identity),
) -> EventSourceResponse:
    """Stream the user's changes as `change` events: which resource changed, not its content.

    - With `since`, the latest change of each resource after that `seq` comes first. A client resumes with the highest
      `seq` it applied
    - Without it, a `cursor` event with the current `seq` comes first. State read after it misses no change
    - `device_id` is the device that made the change, `moved_to` the new key on the event of a renamed resource's old key
    """
    user_id = identity.user_id
    broker = get_change_broker()

    async def events() -> AsyncIterator[dict[str, str]]:
        # Subscribed before the replay, so that a change committed during it is not lost.
        async with broker.subscribe(user_id) as live:
            if since is None:
                delivered = await asyncio.to_thread(head_cursor, get_postgres_pool(), user_id)
                yield {"event": "cursor", "data": json.dumps({"seq": delivered})}
            else:
                delivered = since
                for row in await asyncio.to_thread(latest_changes, get_postgres_pool(), user_id, since):
                    delivered = row["seq"]
                    yield _event(row)
            async for change in live:
                if change["seq"] <= delivered:
                    continue
                delivered = change["seq"]
                yield _event(change)

    return live_stream(events())
