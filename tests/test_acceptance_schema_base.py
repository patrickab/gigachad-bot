"""The base of the schema against the 61 steps it replaced, applied by the code and files of the last commit that ships them."""

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from uuid import uuid4

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb
import pytest

from lib.storage.db_schema import upgrade

OLD_COMMIT = "85e6c5d183"
OLD_UPGRADE = "src/lib/storage/db_schema.py"
OLD_STEP_COUNT = 61
EARLIER_STEP = "0044_usage_daily_host.sql"
LATER_STEPS = ["0058_follow_up_field_names.sql", "0059_model_default_keys.sql"]
REPOSITORY = Path(__file__).resolve().parents[1]
MICROSECONDS = 1_000_000

HISTORY = "SELECT name, checksum, applied_at FROM applied_schema_steps ORDER BY name"


@pytest.fixture
def old_checkout(tmp_path: Path) -> Path:
    command = ["git", "archive", OLD_COMMIT, "db/schema", OLD_UPGRADE]
    archive = subprocess.run(command, cwd=REPOSITORY, check=True, capture_output=True).stdout
    with tarfile.open(fileobj=BytesIO(archive)) as files:
        files.extractall(tmp_path, filter="data")
    assert len(list((tmp_path / "db/schema").iterdir())) == OLD_STEP_COUNT
    return tmp_path


@pytest.fixture
def database_urls(worker_database_url: str | None) -> Iterator[tuple[str, str]]:
    """Two empty databases."""
    if not worker_database_url:
        pytest.skip("POSTGRES_TEST_DATABASE_URL is required for Postgres-backed tests")
    names = [f"schema_base_{uuid4().hex}" for _ in range(2)]
    with psycopg.connect(worker_database_url, autocommit=True) as admin:
        for name in names:
            admin.execute(f"CREATE DATABASE {name}")
        try:
            yield tuple(make_conninfo(worker_database_url, dbname=name) for name in names)
        finally:
            for name in names:
                admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def _apply_old_steps(old_checkout: Path, url: str) -> None:
    command = [sys.executable, old_checkout / OLD_UPGRADE, "upgrade", "--database-url", url]
    subprocess.run(command, check=True, capture_output=True)


def _dump(url: str, *options: str) -> list[str]:
    dump = subprocess.run(["pg_dump", *options, url], check=True, capture_output=True, text=True).stdout
    # These two lines hold a random token per dump.
    return [line for line in dump.splitlines() if not line.startswith(("\\restrict", "\\unrestrict"))]


def _query(url: str, query: str) -> list[tuple]:
    with psycopg.connect(url) as connection:
        return connection.execute(query).fetchall()


def _store_data(url: str) -> None:
    """A user with stored default models in the form before 0059."""
    with psycopg.connect(url) as connection:
        [user_id] = connection.execute("INSERT INTO users (tailscale_login) VALUES ('alice') RETURNING id").fetchone()
        connection.execute(
            "INSERT INTO documents (user_id, key, content) VALUES (%s, 'model/model-defaults.yaml', %s), (%s, 'note.md', %s)",
            (user_id, b"omp_model: a/old\nsmall_model: a/small\n", user_id, b"kept"),
        )


def _store_pending_review(url: str) -> None:
    """A thread whose follow-up has the form before 0058."""
    with psycopg.connect(url) as connection:
        connection.execute("INSERT INTO agent_threads (thread_id, user_id) SELECT 'thread', id FROM users")
        connection.execute(
            "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, title, repo, branch, target, follow_up)"
            " VALUES ('thread', 'ws', true, 'work', '/repo', 'ws/work', 'master', %s)",
            (Jsonb({"kind": "review", "attempt": 2, "step": "reviewing"}),),
        )


def test_a_new_database_equals_one_that_applied_the_old_steps(old_checkout: Path, database_urls: tuple[str, str]):
    new_url, old_url = database_urls
    _apply_old_steps(old_checkout, old_url)
    _store_data(old_url)
    _store_pending_review(old_url)
    old_history = _query(old_url, HISTORY)
    rows_no_step_changes = "SELECT feed::text, look::text, users::text FROM usage_feed feed, claude_limit_look look, users"
    old_rows = _query(old_url, rows_no_step_changes)

    started_at = time.time()
    assert upgrade(new_url) == ["0057_schema.sql", *LATER_STEPS]
    assert upgrade(old_url) == LATER_STEPS

    assert _dump(new_url, "--schema-only") == _dump(old_url, "--schema-only")

    [(feed_count,)] = _query(new_url, "SELECT count(*) FROM usage_feed")
    assert feed_count == 1
    limit_look = "SELECT look::text FROM claude_limit_look look"
    assert _query(new_url, limit_look) == _query(old_url, limit_look)
    [(sequence_start,)] = _query(new_url, "SELECT last_value FROM usage_changes")
    assert abs(sequence_start / MICROSECONDS - started_at) < 60

    assert _query(old_url, rows_no_step_changes) == old_rows
    assert len(old_rows) == 1
    assert _query(old_url, "SELECT key, content, version FROM documents ORDER BY key") == [
        ("model/model-defaults.yaml", b"small_model: a/small\n", 2),
        ("note.md", b"kept", 1),
    ]
    assert _query(old_url, "SELECT follow_up FROM thread_workspaces") == [
        ({"kind": "review", "review_number": 2, "step": "reviewing"},)
    ]
    history = _query(old_url, HISTORY)
    assert set(old_history) < set(history)
    assert len(history) == OLD_STEP_COUNT + 1 + len(LATER_STEPS)


def test_a_database_that_stopped_at_an_earlier_step_is_refused_unchanged_until_it_has_all(
    old_checkout: Path, database_urls: tuple[str, str]
):
    url, _ = database_urls
    later_steps = {path: path.read_text() for path in (old_checkout / "db/schema").iterdir() if path.name > EARLIER_STEP}
    for path in later_steps:
        path.unlink()
    _apply_old_steps(old_checkout, url)
    _store_data(url)
    before = _dump(url)

    with pytest.raises(RuntimeError, match=OLD_COMMIT):
        upgrade(url)

    assert _dump(url) == before

    for path, sql in later_steps.items():
        path.write_text(sql)
    _apply_old_steps(old_checkout, url)
    assert upgrade(url) == LATER_STEPS
