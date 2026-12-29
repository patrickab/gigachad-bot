"""No variable `run-backend.sh` sets reaches a user's program unnoticed, and `/proc` is read right for any process name."""

import os
from pathlib import Path
import re
import subprocess
import sys

from lib.foundation.process_owner import BACKEND_ONLY_ENV, process_stat
from tests.support.processes import requires_proc

RUN_BACKEND = Path(__file__).resolve().parents[4] / "run-backend.sh"
# PATH loses the backend's virtualenv on its own. The origins are no secret: other services read them from the environment file.
MEANT_FOR_USER_PROGRAMS_TOO = {"PATH", "GIGACHAD_CORS_ORIGINS"}
COMMENT_LINE = re.compile(r"^\s*#.*$", re.MULTILINE)
# One `export` may set several variables.
VARIABLE = r""" +(\w+)(?:="[^"\n]*"|='[^'\n]*'|=[^\s"']*)?"""
EXPORT = re.compile(rf"\bexport((?:{VARIABLE})+)")


@requires_proc
def test_a_process_whose_name_holds_spaces_and_brackets_is_read_correctly():
    # The name ends like the fields that follow it, to mislead a reader that cuts at its first bracket.
    code = "open('/proc/self/comm', 'w').write('a) Z 1 1 (b'); print(flush=True); input()"
    with subprocess.Popen(
        [sys.executable, "-S", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True,
    ) as child:
        child.stdout.readline()
        stat = process_stat(child.pid)
        child.communicate(b"\n")

    assert stat.state != "Z"
    assert (stat.parent_pid, stat.process_group) == (os.getpid(), child.pid)
    assert stat.start_ticks >= process_stat(os.getpid()).start_ticks


def test_every_variable_run_backend_exports_is_kept_from_user_programs_or_named_as_meant_for_them():
    code = COMMENT_LINE.sub("", RUN_BACKEND.read_text())
    exported = {name for export in EXPORT.finditer(code) for name in re.findall(VARIABLE, export[1])}

    assert "GIGACHAD_DATABASE_URL" in exported
    assert exported - BACKEND_ONLY_ENV - MEANT_FOR_USER_PROGRAMS_TOO == set()
