"""The schema step that drops the retired keys from the stored default models, on a database that stands at the step before."""

from collections.abc import Iterator
from pathlib import Path
import shutil
from uuid import uuid4

import psycopg
from psycopg.conninfo import make_conninfo
import pytest
import yaml

from lib.model_access.model_provider_store import MODEL_DEFAULTS_FILE, is_valid_document
from lib.storage import db_schema
from lib.storage.storage_namespace import MODEL

STEP = "0059_model_default_keys.sql"
DEFAULTS_KEY = f"{MODEL}/{MODEL_DEFAULTS_FILE}"
CURRENT = {"small_model": "a/small", "vision_model": "a/vision"}
RETIRED = {
    "default_model": "a/chat",
    "sandbox_model": "a/sandbox",
    "omp_model": f"a/{'long name ' * 20}end",
    "memory_model": "",
}


def _yaml(values: dict[str, str]) -> str:
    return yaml.safe_dump(values, sort_keys=False)


@pytest.fixture
def database_url(worker_database_url: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A new database with every step before the tested one, which is then the only pending step."""
    if not worker_database_url:
        pytest.skip("POSTGRES_TEST_DATABASE_URL is required for Postgres-backed tests")
    shipped = db_schema.SCHEMA_DIRECTORY
    for path in shipped.glob("*.sql"):
        if path.name < STEP:
            shutil.copy(path, tmp_path)
    monkeypatch.setattr(db_schema, "SCHEMA_DIRECTORY", tmp_path)
    name = f"model_default_keys_{uuid4().hex}"
    with psycopg.connect(worker_database_url, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            url = make_conninfo(worker_database_url, dbname=name)
            db_schema.upgrade(url)
            shutil.copy(shipped / STEP, tmp_path)
            yield url
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def _after_step(url: str, key: str, content: bytes) -> tuple[bytes, int, bool]:
    """Content, version and whether `updated_at` is unchanged, of a document at version 3 once the step ran."""
    with psycopg.connect(url) as connection:
        [user_id] = connection.execute("INSERT INTO users (tailscale_login) VALUES ('alice') RETURNING id").fetchone()
        connection.execute(
            "INSERT INTO documents (user_id, key, content, version, updated_at) VALUES (%s, %s, %s, 3, '2026-11-22')",
            (user_id, key, content),
        )
    assert db_schema.upgrade(url) == [STEP]
    with psycopg.connect(url) as connection:
        return connection.execute("SELECT content, version, updated_at = '2026-11-22' FROM documents").fetchone()


@pytest.mark.parametrize(
    "stored",
    [
        {**RETIRED, **CURRENT},
        {**CURRENT, **RETIRED},
        {"default_model": "a/chat", "small_model": "a/small", "omp_model": "a/omp", "vision_model": "a/vision"},
    ],
    ids=["retired first", "retired last", "mixed"],
)
def test_retired_keys_go_and_the_current_choices_stay(database_url: str, stored: dict[str, str]):
    assert not is_valid_document(MODEL_DEFAULTS_FILE, _yaml(stored))

    content, version, is_date_kept = _after_step(database_url, DEFAULTS_KEY, _yaml(stored).encode())

    assert is_valid_document(MODEL_DEFAULTS_FILE, content.decode())
    assert yaml.safe_load(content) == CURRENT
    assert (version, is_date_kept) == (4, True)


@pytest.mark.parametrize(
    ("key", "content"),
    [
        (DEFAULTS_KEY, _yaml(CURRENT).encode()),
        (f"{MODEL}/model-providers.yaml", _yaml(RETIRED).encode()),
        ("files/picture.png", b"\x89PNG\xff\x00"),
    ],
    ids=["current defaults", "other document", "binary document"],
)
def test_everything_else_stays_untouched(database_url: str, key: str, content: bytes):
    assert _after_step(database_url, key, content) == (content, 3, True)
