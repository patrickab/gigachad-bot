"""What the LaTeX tests share: a client on one mounted folder, a document in it and project files."""

from pathlib import Path

import pytest

from backend.identity import get_request_identity
from backend.routes import latex as latex_route
from backend.routes.deps import get_file_roots, get_user_scope
from tests.support.file_roots import mounted_roots
from tests.support.routes import request_identity, route_client
from tests.support.scope import RecordingScope

ROOT_SOURCE = "\\documentclass{article}\n\\begin{document}\n\\end{document}\n"


def write_files(base: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


@pytest.fixture(name="scope")
def scope_fixture():
    return RecordingScope()


@pytest.fixture(name="vault")
def vault_fixture(tmp_path):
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
