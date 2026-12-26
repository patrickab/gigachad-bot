"""The real backend app imported anew, for tests of what it reads from `GIGACHAD_CORS_ORIGINS` at import.

Imports the backend, so only for `tests/`.
"""

from collections.abc import Callable
import importlib
import sys
from types import ModuleType

import pytest

import backend
from backend import server, websocket_origin

REIMPORTED_MODULES = ("config", "backend.websocket_origin", "backend.server")


@pytest.fixture(name="reimport_server")
def reimport_server_fixture(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], ModuleType]:
    """Import `backend.server` anew with the given CORS origins; later tests get the original modules back.

    An import also sets the module as attribute of its package, where `monkeypatch.setattr("backend.x.y", ...)` finds it.
    """
    monkeypatch.setattr(backend, "server", server)
    monkeypatch.setattr(backend, "websocket_origin", websocket_origin)

    def reimport(cors_origins: str) -> ModuleType:
        monkeypatch.setenv("GIGACHAD_CORS_ORIGINS", cors_origins)
        for name in REIMPORTED_MODULES:
            monkeypatch.delitem(sys.modules, name)
        return importlib.import_module("backend.server")

    return reimport
