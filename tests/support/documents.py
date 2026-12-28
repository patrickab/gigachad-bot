"""Fixtures that keep library documents off the user's Nextcloud folder and the extraction queue."""

from pathlib import Path

import pytest

from lib.content import attachment_materialize


@pytest.fixture(name="documents_root")
def documents_root_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary folder in place of the Nextcloud mirror."""
    root = tmp_path / "Documents"
    monkeypatch.setattr(attachment_materialize, "DOCUMENTS", root, raising=True)
    return root


@pytest.fixture(name="no_enqueue")
def no_enqueue_fixture(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the PDFs queued for extraction, none of which is extracted."""
    calls: list[str] = []
    monkeypatch.setattr(
        "lib.content.attachment_materialize.extract_queue.enqueue",
        lambda pdf: calls.append(pdf.name),
    )
    return calls
