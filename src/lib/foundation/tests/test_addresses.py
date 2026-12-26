"""The shell and the Python reader of deploy/addresses.json agree, and both refuse what the file does not hold."""

import json
import os
import subprocess

import pytest

from lib.foundation.addresses import ADDRESS_SECTIONS, ADDRESSES_FILE, address, tailnet_port
from tests.shell import REPOSITORY

ENTRIES = [
    (section, entry)
    for section, entries in json.loads(ADDRESSES_FILE.read_text(encoding="utf-8")).items()
    if section in ADDRESS_SECTIONS
    for entry in entries
]


def shell_address(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run `address` of deploy/lib.sh with only PATH and HOME set."""
    return subprocess.run(
        ["bash", "-c", 'source "$0"; address "$@"', str(REPOSITORY / "deploy/lib.sh"), *arguments],
        env={name: os.environ[name] for name in ("PATH", "HOME")},
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(("section", "entry"), ENTRIES)
def test_shell_and_python_give_the_same_address(section: str, entry: str):
    expected = address(section, entry)

    assert shell_address(section, entry).stdout == f"{expected.host}:{expected.port}\n"


def test_shell_gives_the_host_or_the_port_alone():
    # The one entry whose host is not the default loopback address.
    expected = address("production", "postgres")

    assert shell_address("production", "postgres", "host").stdout == f"{expected.host}\n"
    assert shell_address("production", "postgres", "port").stdout == f"{expected.port}\n"


@pytest.mark.parametrize(
    "arguments",
    [
        ("development", "unknown"),
        ("unknown", "backend"),
        ("tailnetPorts", "backend"),
        ("development", "backend", "unknown"),
        ("development",),
    ],
)
def test_shell_refuses_an_unknown_name(arguments: tuple[str, ...]):
    done = shell_address(*arguments)

    assert done.returncode != 0
    assert done.stdout == ""
    assert done.stderr


def test_python_refuses_an_unknown_name():
    with pytest.raises(KeyError):
        address("development", "unknown")
    with pytest.raises(KeyError):
        address("tailnetPorts", "backend")
    with pytest.raises(KeyError):
        tailnet_port("unknown")
