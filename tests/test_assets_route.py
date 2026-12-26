"""The asset route: revalidation, ranges, stored media type, sandbox policy, 404s, and the restore of MinerU images from Nextcloud."""

import pytest

from backend.identity import get_request_identity
from backend.routes import assets as assets_route
from lib.assistant.sandbox_service import PLOTLY_MEDIA_TYPE
from tests.support.database import (  # noqa: F401
    asset_store_fixture,
    clean_database_fixture,
    database_url_fixture,
    make_asset_store,
    postgres_pool_fixture,
)
from tests.support.documents import documents_root_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")


def _client(asset_store, *, has_host_access: bool):
    return route_client(
        assets_route.router,
        overrides={assets_route.get_asset_store: asset_store, get_request_identity: request_identity(has_host_access)},
    )


@pytest.mark.parametrize("copy", ["images/paper/paper-1.png", "images/paper-1.png"])
def test_a_missing_mineru_image_is_restored_from_either_disk_layout(asset_store, documents_root, copy):
    disk = documents_root / "Mineru" / copy
    disk.parent.mkdir(parents=True)
    disk.write_bytes(b"\x89PNG restored")

    served = _client(asset_store, has_host_access=True).get("/api/assets/Mineru/images/paper/paper-1.png")

    assert served.status_code == 200
    assert served.content == b"\x89PNG restored"
    disk.unlink()
    assert asset_store.read("Mineru/images/paper/paper-1.png").content == b"\x89PNG restored"


def test_only_host_logins_restore_from_disk_and_nothing_outside_mineru_images(asset_store, documents_root):
    for copy in ("Mineru/images/paper/paper-1.png", "PDFs/paper.pdf"):
        (documents_root / copy).parent.mkdir(parents=True, exist_ok=True)
        (documents_root / copy).write_bytes(b"on disk")

    assert _client(asset_store, has_host_access=False).get("/api/assets/Mineru/images/paper/paper-1.png").status_code == 404
    assert _client(asset_store, has_host_access=True).get("/api/assets/PDFs/paper.pdf").status_code == 404
    assert asset_store.list() == []


PHOTO = "attachment/chat/chat-1/photo.png"


def _refuse_read(logical_path):
    raise AssertionError(f"read the whole content of {logical_path}")


def test_a_matching_etag_answers_304_without_reading_the_content(asset_store, monkeypatch):
    asset_store.write("upload", PHOTO, b"\x89PNG body")
    client = _client(asset_store, has_host_access=False)
    etag = client.get(f"/api/assets/{PHOTO}").headers["etag"]
    monkeypatch.setattr(asset_store, "read", _refuse_read)

    revalidated = client.get(f"/api/assets/{PHOTO}", headers={"If-None-Match": etag})

    assert (revalidated.status_code, revalidated.content) == (304, b"")
    assert revalidated.headers["etag"] == etag


def test_a_byte_range_is_served_without_reading_the_whole_content(asset_store, monkeypatch):
    asset_store.write("upload", PHOTO, b"0123456789")
    monkeypatch.setattr(asset_store, "read", _refuse_read)

    part = _client(asset_store, has_host_access=False).get(f"/api/assets/{PHOTO}", headers={"Range": "bytes=2-5"})

    assert (part.status_code, part.content) == (206, b"2345")
    assert part.headers["content-range"] == "bytes 2-5/10"


def test_the_etag_of_a_deleted_asset_does_not_match_its_successor(asset_store):
    client = _client(asset_store, has_host_access=False)
    asset_store.write("upload", PHOTO, b"old image")
    old_etag = client.get(f"/api/assets/{PHOTO}").headers["etag"]
    asset_store.delete(PHOTO)
    asset_store.write("upload", PHOTO, b"new image")

    served = client.get(f"/api/assets/{PHOTO}", headers={"If-None-Match": old_etag})

    assert (served.status_code, served.content) == (200, b"new image")


def test_the_stored_media_type_wins_over_the_file_name(asset_store):
    asset_store.write("upload", PHOTO, b"RIFF", mime="image/webp")

    served = _client(asset_store, has_host_access=False).get(f"/api/assets/{PHOTO}")

    assert served.headers["content-type"] == "image/webp"


def test_an_html_asset_is_sandboxed_and_a_pdf_asset_is_not(asset_store):
    page, paper = "attachment/chat/chat-1/page.html", "PDFs/paper.pdf"
    asset_store.write("upload", page, b"<script>alert(1)</script>", mime="text/html")
    asset_store.write("pdf", paper, b"%PDF-1.7", mime="application/pdf")
    client = _client(asset_store, has_host_access=False)

    served_page, served_paper = client.get(f"/api/assets/{page}"), client.get(f"/api/assets/{paper}")

    assert (served_page.status_code, served_page.headers["content-security-policy"]) == (200, "sandbox")
    assert served_paper.status_code == 200
    assert "content-security-policy" not in served_paper.headers


def test_another_users_asset_is_404_also_with_a_matching_etag(asset_store, postgres_pool):
    asset_store.write("upload", PHOTO, b"\x89PNG body")
    etag = _client(asset_store, has_host_access=False).get(f"/api/assets/{PHOTO}").headers["etag"]
    bob, _ = make_asset_store(postgres_pool, "bob@example.test")

    foreign = _client(bob, has_host_access=False).get(f"/api/assets/{PHOTO}", headers={"If-None-Match": etag})

    assert (foreign.status_code, foreign.json()) == (404, {"detail": "Asset not found"})


def test_a_plot_figure_is_cached_for_good_and_may_be_compressed(asset_store):
    key = f"sandbox/assets/{'a' * 64}"
    asset_store.write("sandbox", key, b'{"data": []}', mime=PLOTLY_MEDIA_TYPE)

    served = _client(asset_store, has_host_access=False).get(f"/api/assets/{key}")

    assert served.json() == {"data": []}
    assert served.headers["cache-control"] == "private, max-age=31536000, immutable"
    assert served.headers["etag"].startswith('W/"')  # A strong one would name the uncompressed bytes only.
