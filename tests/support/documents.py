"""Fixtures keeping library documents off the user's Nextcloud mirror and the extraction queue (package content)."""

from pathlib import Path

import pytest

from lib.content import attachment_materialize


@pytest.fixture(name="documents_root")
def documents_root_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the Nextcloud mirror root at a tmp dir; ``attachment_materialize`` reads it at call time."""
    root = tmp_path / "Documents"
    monkeypatch.setattr(attachment_materialize, "DOCUMENTS", root, raising=True)
    return root


@pytest.fixture(name="no_enqueue")
def no_enqueue_fixture(monkeypatch: pytest.MonkeyPatch):
    """Replace extract_queue.enqueue with a recorder so tests never touch the
    real asyncio queue or run MinerU. Records the PDF name each call queued."""
    calls: list[str] = []
    monkeypatch.setattr(
        "lib.content.attachment_materialize.extract_queue.enqueue",
        lambda pdf: calls.append(pdf.name),
    )
    return calls
