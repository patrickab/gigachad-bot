"""Fixtures of the LaTeX route tests: a client on one mounted folder and a document in it (the backend, so only for `tests/`)."""

import pytest

from backend.identity import get_request_identity
from backend.routes import latex as latex_route
from backend.routes.deps import get_file_roots, get_user_scope
from tests.support.file_roots import mounted_roots
from tests.support.routes import request_identity, route_client
from tests.support.scope import RecordingScope


@pytest.fixture(name="scope")
def scope_fixture():
    return RecordingScope()


@pytest.fixture(name="vault")
def vault_fixture(tmp_path):
    """The only mount of `tex_client`."""
    path = tmp_path / "vault"
    path.mkdir()
    return path


@pytest.fixture(name="tex_client")
def tex_client_fixture(vault, scope):
    """A host-access client whose only mount is `vault`."""
    return route_client(
        latex_route.router,
        overrides={
            get_request_identity: request_identity(),
            get_file_roots: mounted_roots(vault),
            get_user_scope: scope,
        },
    )


@pytest.fixture(name="document")
def document_fixture(vault):
    source = vault / "paper" / "main.tex"
    source.parent.mkdir(parents=True)
    source.write_text("\\documentclass{article}\n", encoding="utf-8")
    return source
