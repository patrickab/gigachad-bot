"""The store of agents, skills and connectors, relayed from genai-host. Host access only.

- genai-host's refusals keep their status and sentence
- A read ends when its client goes away, an install or removal runs on
"""

import asyncio
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.http_plumbing import http_errors
from backend.identity import host_access_only
from lib.model_access import genai_host
from lib.model_access.generated_models import StoreItemDetail, StoreItemPage

_CLIENT_CLOSED_REQUEST = 499

router = APIRouter(prefix="/api/library", tags=["library"], dependencies=[host_access_only("library")])


class StoreEntry(BaseModel):
    kind: str
    catalogue: str
    entry: str


class ConnectorAddress(BaseModel):
    url: str
    name: str | None = None


@contextmanager
def _readable_errors() -> Iterator[None]:
    """Answer 503 with a sentence for the user while genai-host does not answer."""
    unanswered = "The store cannot be reached because genai-host does not answer."
    with http_errors((genai_host.GenaiHostUnavailable, 503, unanswered)):
        yield


async def _client_departure(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _while_client_waits[Answer](request: Request, read: Coroutine[None, None, Answer]) -> Answer:
    """The answer of *read*, which is cancelled when the client goes away."""
    reading = asyncio.create_task(read)
    departure = asyncio.create_task(_client_departure(request))
    try:
        await asyncio.wait((reading, departure), return_when=asyncio.FIRST_COMPLETED)
        if not reading.done():
            raise HTTPException(status_code=_CLIENT_CLOSED_REQUEST, detail="The client went away")
        return reading.result()
    finally:
        reading.cancel()
        departure.cancel()


@router.get("/items")
async def get_items(
    request: Request, kind: str, source: str | None = None, query: str | None = None, cursor: str | None = None
) -> StoreItemPage:
    with _readable_errors():
        return await _while_client_waits(request, genai_host.library_items(kind, source, query, cursor))


@router.get("/item")
async def get_item(request: Request, kind: str, catalogue: str, entry: str) -> StoreItemDetail:
    with _readable_errors():
        return await _while_client_waits(request, genai_host.library_item(kind, catalogue, entry))


@router.post("/install")
async def post_install(body: StoreEntry) -> StoreItemDetail:
    with _readable_errors():
        return await genai_host.install_library_item(body.kind, body.catalogue, body.entry)


@router.post("/connectors")
async def post_connector(body: ConnectorAddress) -> StoreItemDetail:
    with _readable_errors():
        return await genai_host.add_library_connector(body.url, body.name)


@router.delete("/items/{installed_id}", status_code=204)
async def delete_item(installed_id: str) -> None:
    with _readable_errors():
        await genai_host.remove_library_item(installed_id)
