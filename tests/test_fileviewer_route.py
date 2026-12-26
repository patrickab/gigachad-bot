"""The raw file route's sandbox policy, for stored documents and for files on the host's disk."""

import pytest

from backend.routes import fileviewer as fileviewer_route
from tests.support.database import clean_database_fixture, data_store_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.file_roots import mounted_roots
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

RAW_URL = "/api/fileviewer/raw"


@pytest.fixture(params=["stored", "on disk"])
def raw_file(request, data_store, tmp_path):
    """Create a file in the storage under test and return a function that requests it from the raw route."""
    client = route_client(
        fileviewer_route.router,
        overrides={
            fileviewer_route.get_file_roots: mounted_roots(tmp_path),
            fileviewer_route.get_document_store: data_store,
            fileviewer_route.get_asset_store: None,
        },
    )

    def create(name: str, content: bytes):
        if request.param == "stored":
            path = f"project/notes/{name}"
            data_store.write_bytes(path, content)
        else:
            path = str(tmp_path / name)
            (tmp_path / name).write_bytes(content)
        return lambda **headers: client.get(RAW_URL, params={"path": path}, headers=headers)

    return create


def test_html_is_sandboxed_whole_as_a_range_and_unchanged(raw_file):
    get_page = raw_file("page.html", b"<script>alert(1)</script>")

    whole = get_page()
    part = get_page(Range="bytes=0-7")
    unchanged = get_page(**{"If-None-Match": whole.headers["etag"]})

    assert (whole.status_code, part.status_code, unchanged.status_code) == (200, 206, 304)
    assert part.content == b"<script>"
    policies = [response.headers.get("content-security-policy") for response in (whole, part, unchanged)]
    assert policies == ["sandbox"] * 3


def test_a_pdf_is_not_sandboxed(raw_file):
    paper = raw_file("paper.pdf", b"%PDF-1.7")()

    assert (paper.status_code, paper.headers["content-type"]) == (200, "application/pdf")
    assert "content-security-policy" not in paper.headers
