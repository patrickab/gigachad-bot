"""Client, signed-in identity and database of the route tests. Imports the backend, so only for `tests/`.

Importing this module makes FastAPI analyse each module-level dependency once per process, which keeps the clients fast.
"""

from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, FastAPI
from fastapi.dependencies import utils as fastapi_dependencies
from fastapi.dependencies.models import Dependant
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool
import pytest
from starlette.routing import BaseRoute
from starlette.types import Receive, Scope, Send

from backend.identity import RequestIdentity
from backend.routes import documents as documents_route
from backend.routes.deps import (
    get_asset_store,
    get_disk_files,
    get_document_store,
    get_file_roots,
    get_project_store,
    get_references,
    get_relocate,
)
from backend.routes.upstream import UPSTREAM_ERRORS
from lib.content.chat_store import ChatStore
from lib.content.project_store import ProjectStore
from lib.content.references import References
from lib.host_files.disk_files import DiskFiles
from lib.host_files.file_roots import FileRoots
from tests.support.scope import RecordingScope
from tests.support.stores import MemoryAssetStore, MemoryDataStore

_analyse_dependency = fastapi_dependencies.get_dependant
_analysed_dependencies: dict[tuple[Any, ...], Dependant] = {}


def _is_made_in_function(call: Callable[..., Any]) -> bool:
    return "<locals>" in getattr(call, "__qualname__", "")


def _analyse_dependency_once(
    *, own_oauth_scopes: list[str] | None = None, parent_oauth_scopes: list[str] | None = None, **dependency: Any
) -> Dependant:
    """FastAPI's `get_dependant`, answering a repeated call for a module-level dependency with the first result."""
    # Keeping the analysis of a function made in a test would keep that test's objects
    if _is_made_in_function(dependency["call"]):
        return _analyse_dependency(
            own_oauth_scopes=own_oauth_scopes, parent_oauth_scopes=parent_oauth_scopes, **dependency
        )
    key = (tuple(own_oauth_scopes or ()), tuple(parent_oauth_scopes or ()), frozenset(dependency.items()))
    if key not in _analysed_dependencies:
        _analysed_dependencies[key] = _analyse_dependency(
            own_oauth_scopes=own_oauth_scopes, parent_oauth_scopes=parent_oauth_scopes, **dependency
        )
    return _analysed_dependencies[key]


fastapi_dependencies.get_dependant = _analyse_dependency_once

_serving_app: ContextVar[FastAPI] = ContextVar("serving_app")
# By id, since routers are unhashable; the kept routes hold the routers, so no id is given twice
_routes_by_router_ids: dict[tuple[int, ...], list[BaseRoute]] = {}


class _ServingAppOverrides:
    """The dependency overrides of the app that serves the current request: built routes keep one place to look them up."""

    @property
    def dependency_overrides(self) -> dict[Callable[..., Any], Callable[..., Any]]:
        return _serving_app.get().dependency_overrides


class _SharedRoutesApp(FastAPI):
    """An app that names itself to the shared routes while it serves a request."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        token = _serving_app.set(self)
        try:
            await super().__call__(scope, receive, send)
        finally:
            _serving_app.reset(token)


def _shared_routes(routers: tuple[APIRouter, ...]) -> list[BaseRoute]:
    """The routes of *routers*, built once per process, without a router's own lifespan."""
    router_ids = tuple(id(router) for router in routers)
    if router_ids not in _routes_by_router_ids:
        shared_router = APIRouter(dependency_overrides_provider=_ServingAppOverrides())
        for router in routers:
            shared_router.include_router(router)
        _routes_by_router_ids[router_ids] = shared_router.routes
    return _routes_by_router_ids[router_ids]


def request_identity(has_host_access: bool = True, user_id: UUID | None = None) -> RequestIdentity:
    """A signed-in user, a random one if no *user_id* is given."""
    return RequestIdentity(user_id or uuid4(), "me@example.test", None, has_host_access)


@pytest.fixture(name="pool")
def route_pool_fixture(postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch) -> ConnectionPool:
    """`postgres_pool`, which the routes then use as well."""
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


def _returning(value: Any) -> Callable[[], Any]:
    return lambda: value


def route_client(*routers: APIRouter, overrides: Mapping[Callable[..., Any], Any] | None = None) -> TestClient:
    """A client of a bare app with *routers*, each dependency in *overrides* answering its fixed value."""
    app = _SharedRoutesApp(exception_handlers=UPSTREAM_ERRORS)
    app.router.routes.extend(_shared_routes(routers))
    for dependency, value in (overrides or {}).items():
        app.dependency_overrides[dependency] = _returning(value)
    return TestClient(app)


def document_route_client(roots: FileRoots, scope: RecordingScope) -> TestClient:
    """A client of the document routes over empty memory stores and the mounts of *roots*."""
    docs, assets = MemoryDataStore(), MemoryAssetStore()
    overrides = {
        get_file_roots: roots,
        get_project_store: ProjectStore(ChatStore(data_store=docs), rename=lambda *_: None),
        get_document_store: docs,
        get_asset_store: assets,
        get_relocate: lambda old, new: None,
        get_references: References(docs, assets),
        get_disk_files: DiskFiles(roots, scope),
    }
    return route_client(documents_route.router, overrides=overrides)
