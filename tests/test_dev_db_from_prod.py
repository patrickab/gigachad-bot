"""`scripts/dev-db-from-prod.sh` leaves nothing pending in the copy that would wake production's threads.

`docker` and `systemctl` are fakes on `PATH`: `docker` records the SQL the script sends to `psql`, no container is touched.
The recorded statements then run in the test database, on a temporary table that hides the real `thread_workspaces`.
"""

from pathlib import Path

import psycopg
from psycopg import sql
import pytest

from tests.shell import REPOSITORY, environment_with, fake_command, run_script
from tests.support.database import database_url_fixture  # noqa: F401

SCRIPT = REPOSITORY / "scripts" / "dev-db-from-prod.sh"
# Statements hold line breaks at will, so a NUL ends each.
RECORD_STATEMENTS = r"""
while (( $# )); do
  if [[ $1 == -c || $1 == -qc ]]; then printf '%s\0' "$2" >>"$STATEMENTS"; shift; fi
  shift
done
"""


@pytest.fixture
def clearing_statements(tmp_path: Path) -> list[str]:
    """What a run of the script sends to change `thread_workspaces`."""
    statements = tmp_path / "statements"
    fake_command(tmp_path, "docker", RECORD_STATEMENTS)
    fake_command(tmp_path, "systemctl", "")
    result = run_script(SCRIPT, environment_with(tmp_path, STATEMENTS=str(statements)))
    assert result.returncode == 0, result.stderr
    return [statement for statement in statements.read_text().split("\0") if "thread_workspaces" in statement]


@pytest.mark.parametrize(
    ("present", "missing"),
    [
        (["follow_up", "worktree_request"], []),
        (["follow_up"], ["worktree_request"]),
        (["worktree_request"], ["follow_up"]),
    ],
)
def test_the_copy_carries_no_pending_wake(
    database_url: str, clearing_statements: list[str], present: list[str], missing: list[str]
) -> None:
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute("CREATE TEMP TABLE thread_workspaces (LIKE public.thread_workspaces INCLUDING DEFAULTS)")
        connection.execute(
            "INSERT INTO thread_workspaces"
            " (thread_id, workspace_id, is_opener, title, repo, branch, target, follow_up, worktree_request)"
            " VALUES ('thread', 'workspace', true, 'title', '/repo', 'branch', 'master', '{}', '{}')"
        )
        for column in missing:
            connection.execute(sql.SQL("ALTER TABLE thread_workspaces DROP COLUMN {}").format(sql.Identifier(column)))

        for statement in clearing_statements:
            connection.execute(statement)

        columns = sql.SQL(", ").join(map(sql.Identifier, present))
        pending = connection.execute(sql.SQL("SELECT {} FROM thread_workspaces").format(columns)).fetchone()
    assert pending == (None,) * len(present)
