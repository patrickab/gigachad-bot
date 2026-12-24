"""Client and signed-in identity of the route tests.

- FastAPI builds an included router's routes at an app's first request, about 0.2 s of CPU for the thread routes. So all
  clients of the same routers share the built routes, and only those: app, overrides, state and cookies are the client's own
- Built routes keep the object they look dependency overrides up in. The shared ones keep `_ServingAppOverrides`, which
  answers with the overrides of the app that serves the current request
"""

from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from starlette.routing import BaseRoute
from starlette.types import Receive, Scope, Send

from backend.identity import RequestIdentity
from backend.routes.upstream import UPSTREAM_ERRORS

_serving_app: ContextVar[FastAPI] = ContextVar("serving_app")
# Routers compare by their routes and are unhashable. Their ids stay unique, as the kept routes hold the routers
_routes_by_router_ids: dict[tuple[int, ...], list[BaseRoute]] = {}


class _ServingAppOverrides:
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
    """The routes of *routers*, built once per process. A router's own lifespan is not carried over; no route module has one."""
    router_ids = tuple(id(router) for router in routers)
    if router_ids not in _routes_by_router_ids:
        shared_router = APIRouter(dependency_overrides_provider=_ServingAppOverrides())
        for router in routers:
            shared_router.include_router(router)
        _routes_by_router_ids[router_ids] = shared_router.routes
    return _routes_by_router_ids[router_ids]


def request_identity(has_host_access: bool = True) -> RequestIdentity:
    """A fresh identity for me@example.test without a device."""
    return RequestIdentity(uuid4(), "me@example.test", None, has_host_access)


def _returning(value: Any) -> Callable[[], Any]:
    return lambda: value


def route_client(*routers: APIRouter, overrides: Mapping[Callable[..., Any], Any] | None = None) -> TestClient:
    """A client for *routers* mounted on a bare app, each dependency in *overrides* answering its fixed value."""
    app = _SharedRoutesApp(exception_handlers=UPSTREAM_ERRORS)
    app.router.routes.extend(_shared_routes(routers))
    for dependency, value in (overrides or {}).items():
        app.dependency_overrides[dependency] = _returning(value)
    return TestClient(app)
