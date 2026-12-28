"""No variable `run-backend.sh` sets reaches a user's program unnoticed."""

from pathlib import Path
import re

from lib.foundation.process_owner import BACKEND_ONLY_ENV

RUN_BACKEND = Path(__file__).resolve().parents[4] / "run-backend.sh"
# PATH loses the backend's virtualenv on its own. The origins are no secret: other services read them from the environment file.
MEANT_FOR_USER_PROGRAMS_TOO = {"PATH", "GIGACHAD_CORS_ORIGINS"}
COMMENT_LINE = re.compile(r"^\s*#.*$", re.MULTILINE)
# One `export` may set several variables.
VARIABLE = r""" +(\w+)(?:="[^"\n]*"|='[^'\n]*'|=[^\s"']*)?"""
EXPORT = re.compile(rf"\bexport((?:{VARIABLE})+)")


def test_every_variable_run_backend_exports_is_kept_from_user_programs_or_named_as_meant_for_them():
    code = COMMENT_LINE.sub("", RUN_BACKEND.read_text())
    exported = {name for export in EXPORT.finditer(code) for name in re.findall(VARIABLE, export[1])}

    assert "GIGACHAD_DATABASE_URL" in exported
    assert exported - BACKEND_ONLY_ENV - MEANT_FOR_USER_PROGRAMS_TOO == set()
