"""Fixtures for documents in folders and stores of a test, off the user's Nextcloud folder and the extraction queue."""

from pathlib import Path

import pytest

import config
from lib.content import attachment_materialize
from tests.support.stores import MemoryDataStore


@pytest.fixture(name="documents_root")
def documents_root_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary folder in place of the Nextcloud mirror."""
    root = tmp_path / "Documents"
    monkeypatch.setattr(attachment_materialize, "DOCUMENTS", root, raising=True)
    return root


@pytest.fixture(name="documents")
def documents_fixture(documents_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`documents_root`, which the rest of the app then takes for the documents folder as well."""
    monkeypatch.setattr(config, "DOCUMENTS", documents_root)
    return documents_root


@pytest.fixture(name="root")
def workbench_root_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary workbench folder, not yet created."""
    root = tmp_path / "workbench"
    monkeypatch.setattr(config, "WORKBENCH", root)
    return root


@pytest.fixture(name="vault")
def vault_fixture(tmp_path: Path) -> Path:
    """An empty folder of the user's own files."""
    vault = tmp_path / "vault"
    vault.mkdir()
    return vault


@pytest.fixture(name="docs")
def document_store_fixture() -> MemoryDataStore:
    return MemoryDataStore()


@pytest.fixture(name="no_enqueue")
def no_enqueue_fixture(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the PDFs queued for extraction, none of which is extracted."""
    calls: list[str] = []
    monkeypatch.setattr(
        "lib.content.attachment_materialize.extract_queue.enqueue",
        lambda pdf: calls.append(pdf.name),
    )
    return calls
