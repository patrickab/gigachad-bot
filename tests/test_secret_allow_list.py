"""The owner's secret allow list: parsing, literals vs references (over a stubbed `op` CLI), refused files."""

import os
from pathlib import Path
import sys

import pytest

from lib import secret_allow_list
from lib.secret_allow_list import AllowListRefused, SecretNameUnknown

REFERENCED_VALUE = "fetched-from-1password"
FAKE_ONE_PASSWORD = f"""#!{sys.executable}
import sys
if sys.argv[-1] == "op://Private/aws/key":
    print("{REFERENCED_VALUE}", end="")
else:
    sys.exit("[ERROR] could not read secret")
"""


@pytest.fixture
def allow_list(tmp_path, monkeypatch) -> Path:
    fake_op = tmp_path / "op"
    fake_op.write_text(FAKE_ONE_PASSWORD)
    fake_op.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")
    path = tmp_path / "secrets.env"
    monkeypatch.setenv("GIGACHAD_SECRETS_FILE", str(path))
    return path


def _write(path: Path, text: str, mode: int = 0o600) -> None:
    path.write_text(text)
    path.chmod(mode)


def test_names_are_sorted_and_comments_and_blank_lines_skipped(allow_list):
    _write(allow_list, "# tokens\n\nNPM_TOKEN=abc\n  # indented comment\nAWS_KEY=op://Private/aws/key\n_X1=y\n")

    assert secret_allow_list.allowed_names() == ["AWS_KEY", "NPM_TOKEN", "_X1"]


def test_a_literal_resolves_to_itself_and_a_reference_is_fetched(allow_list):
    _write(allow_list, "LITERAL=plain=value\nREFERENCED=op://Private/aws/key\n")

    assert secret_allow_list.resolve("LITERAL") == "plain=value"
    assert secret_allow_list.resolve("REFERENCED") == REFERENCED_VALUE


def test_an_unknown_name_is_refused(allow_list):
    _write(allow_list, "KNOWN=value\n")

    with pytest.raises(SecretNameUnknown):
        secret_allow_list.resolve("UNKNOWN")


def test_a_missing_file_is_an_empty_list(allow_list):
    assert secret_allow_list.allowed_names() == []
    with pytest.raises(SecretNameUnknown):
        secret_allow_list.resolve("ANY")


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o620, 0o602])
def test_a_file_shared_with_group_or_others_is_refused(allow_list, mode):
    _write(allow_list, "TOKEN=hidden-value\n", mode)

    with pytest.raises(AllowListRefused, match="mode") as refusal:
        secret_allow_list.allowed_names()
    assert str(allow_list) in str(refusal.value)


@pytest.mark.parametrize(
    "line", ["lower=hidden-value", "1TOKEN=hidden-value", "NO_SEPARATOR", "EMPTY=", "TO-KEN=hidden-value", "TOKEN=x\nTOKEN=y"]
)
def test_a_malformed_line_refuses_the_whole_file_without_showing_it(allow_list, line):
    _write(allow_list, f"GOOD=value\n{line}\n")

    with pytest.raises(AllowListRefused, match=r"line \d+") as refusal:
        secret_allow_list.resolve("GOOD")
    assert "hidden-value" not in str(refusal.value)
    assert str(allow_list) in str(refusal.value)
