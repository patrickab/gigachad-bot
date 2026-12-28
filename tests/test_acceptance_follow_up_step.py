"""Schema step 0058 keeps follow-ups and worktree requests that are pending while it is deployed."""

from collections.abc import Iterator
from pathlib import Path
import shutil
from uuid import uuid4

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
import pytest

from lib.storage import db_schema
from lib.threads import workspace_follow_up_store
from lib.threads.workspace_follow_up_store import PendingMerge, PendingReview, PendingWake, WorktreeRequest
from tests.support.database import create_user

STEP = "0058_follow_up_field_names.sql"
OLD_FILLERS = {"turn": None, "skips_gates": False, "is_merge_called_off": False}
OLD_WAKE_CHOICE = {"after_merge": "Then the table.", "new_worktree": True}
OLD_NO_WAKE = {"after_merge": None, "new_worktree": False}

FOLLOW_UPS = {
    "review": (
        OLD_FILLERS | OLD_WAKE_CHOICE | {"kind": "review", "attempt": 2, "step": "reviewing", "is_merge_called_off": True},
        PendingReview(
            review_number=2, step="reviewing", is_merge_called_off=True, wake_notes="Then the table.", wakes_in_new_worktree=True
        ),
    ),
    "merge": (
        OLD_FILLERS | OLD_WAKE_CHOICE | {"kind": "fix", "attempt": 1, "step": "waiting", "turn": "turn-1", "skips_gates": True},
        PendingMerge(
            fix_attempt=1, step="waiting", turn="turn-1", skips_gates=True, wake_notes="Then the table.", wakes_in_new_worktree=True
        ),
    ),
    "first-merge": (OLD_FILLERS | OLD_NO_WAKE | {"kind": "fix", "attempt": None, "step": "landing"}, PendingMerge(step="landing")),
    "wake": (
        OLD_FILLERS | {"kind": "continue", "attempt": 3, "step": "landed", "after_merge": "", "new_worktree": False},
        PendingWake(used_tries=3, wake_notes=""),
    ),
}
REQUESTS = {
    "request": ({"task": "Chart.", "step": "telling", "attempt": 4}, WorktreeRequest(task="Chart.", step="telling", used_tries=4)),
    "first-request": ({"task": "Chart.", "step": "waiting", "attempt": None}, WorktreeRequest(task="Chart.")),
}


@pytest.fixture
def pool_before_step(
    worker_database_url: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ConnectionPool]:
    """An own database that has every step before `STEP`."""
    if not worker_database_url:
        pytest.skip("POSTGRES_TEST_DATABASE_URL is required for Postgres-backed tests")
    for path in db_schema.SCHEMA_DIRECTORY.glob("*.sql"):
        if path.name < STEP:
            shutil.copy(path, tmp_path)
    name = f"follow_up_step_{uuid4().hex}"
    with psycopg.connect(worker_database_url, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            url = make_conninfo(worker_database_url, dbname=name)
            with monkeypatch.context() as patch:
                patch.setattr(db_schema, "SCHEMA_DIRECTORY", tmp_path)
                assert db_schema.upgrade(url)[-1] == "0057_workspace_review_rulings.sql"
            with ConnectionPool(url, min_size=1, max_size=2) as pool:
                yield pool
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def _store(pool: ConnectionPool, thread_id: str, follow_up: dict | None = None, request: dict | None = None) -> None:
    user_id = create_user(pool)
    with pool.connection() as connection:
        connection.execute("INSERT INTO agent_threads (thread_id, user_id) VALUES (%s, %s)", (thread_id, user_id))
        connection.execute(
            "INSERT INTO thread_workspaces"
            " (thread_id, workspace_id, is_opener, title, repo, branch, target, follow_up, worktree_request)"
            " VALUES (%s, %s, true, 'work', '/repo', 'ws/work', 'master', %s, %s)",
            (thread_id, f"ws-{thread_id}", follow_up and Jsonb(follow_up), request and Jsonb(request)),
        )


def test_what_was_pending_continues_where_it_was(pool_before_step: ConnectionPool):
    pool = pool_before_step
    for thread_id, (old_form, _) in FOLLOW_UPS.items():
        _store(pool, thread_id, follow_up=old_form)
    for thread_id, (old_form, _) in REQUESTS.items():
        _store(pool, thread_id, request=old_form)
    _store(pool, "idle")

    assert STEP in db_schema.upgrade(pool.conninfo)

    assert workspace_follow_up_store.pending_follow_ups(pool) == {key: new for key, (_, new) in FOLLOW_UPS.items()}
    assert workspace_follow_up_store.due_worktree_requests(pool) == {key: new for key, (_, new) in REQUESTS.items()}
    with pool.connection() as connection:
        idle = connection.execute("SELECT follow_up, worktree_request FROM thread_workspaces WHERE thread_id = 'idle'").fetchone()
    assert idle == (None, None)
