"""Which environment the heavy jobs run in, and the error without a current one."""

from pathlib import Path

import pytest

from lib.foundation import heavy_jobs
from lib.foundation.git import run_git
from lib.foundation.heavy_jobs import (
    INSTALL_COMMAND,
    MAIN_CHECKOUT_VARIABLE,
    HeavyJobsEnvironmentError,
    environment_error,
    heavy_jobs_python,
)

# Answers as `uv sync --frozen --check`: an environment is current when it holds the file `current`.
UV_STAND_IN = """#!/bin/sh
[ "$*" = "sync --frozen --check --project src/heavy_jobs" ] && [ -e "$UV_PROJECT_ENVIRONMENT/current" ]
"""


@pytest.fixture
def checkouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The main checkout and the linked worktree whose code runs, neither with an environment."""
    main, own = tmp_path / "main", tmp_path / "own"
    main.mkdir()
    run_git(main, "init", "--quiet")
    identity = ("-c", "user.name=t", "-c", "user.email=t@t")
    run_git(main, *identity, "commit", "--quiet", "--allow-empty", "--message", "first")
    run_git(main, "worktree", "add", "--quiet", str(own))

    uv = tmp_path / "commands/uv"
    uv.parent.mkdir()
    uv.write_text(UV_STAND_IN)
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(uv.parent), prepend=":")
    monkeypatch.setattr(heavy_jobs, "CHECKOUT", own)
    return main, own


def add_environment(checkout: Path, *, is_current: bool = True) -> Path:
    environment = checkout / "src/heavy_jobs/.venv"
    environment.mkdir(parents=True)
    if is_current:
        (environment / "current").touch()
    return environment


def test_the_own_checkouts_environment_wins_over_the_main_checkouts(checkouts: tuple[Path, Path]) -> None:
    main, own = checkouts
    main_environment = add_environment(main)
    assert heavy_jobs_python() == main_environment / "bin/python"

    own_environment = add_environment(own)
    assert heavy_jobs_python() == own_environment / "bin/python"


def test_an_export_without_git_takes_the_environment_of_the_checkout_named_to_it(
    checkouts: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main, _ = checkouts
    export = tmp_path / "export"
    export.mkdir()
    monkeypatch.setattr(heavy_jobs, "CHECKOUT", export)
    monkeypatch.setenv(MAIN_CHECKOUT_VARIABLE, str(main))
    main_environment = add_environment(main)

    assert heavy_jobs_python() == main_environment / "bin/python"


def test_a_missing_environment_names_the_install_command_and_the_main_checkout(checkouts: tuple[Path, Path]) -> None:
    main, _ = checkouts

    with pytest.raises(HeavyJobsEnvironmentError) as error:
        heavy_jobs_python()

    assert f"missing. Run in {main}: {INSTALL_COMMAND}" in str(error.value)


def test_production_installs_the_environment_in_its_own_checkout(
    checkouts: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, own = checkouts
    monkeypatch.setenv("GIGACHAD_ENV", "production")

    with pytest.raises(HeavyJobsEnvironmentError) as error:
        heavy_jobs_python()

    assert f"Run in {own}: {INSTALL_COMMAND}" in str(error.value)


def test_an_environment_an_install_holds_is_no_error(checkouts: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    main, _ = checkouts
    assert environment_error() is not None

    add_environment(main, is_current=False)
    (main.parent / "commands/uv").write_text("#!/bin/sh\nexec sleep 30\n")
    monkeypatch.setattr(heavy_jobs, "_INSTALL_RUNNING_AFTER_SECONDS", 0.1)
    assert environment_error() is None


@pytest.mark.parametrize("holder", ["main", "own"])
def test_a_stale_environment_names_the_install_command_and_its_checkout(checkouts: tuple[Path, Path], holder: str) -> None:
    main, own = checkouts
    checkout = main if holder == "main" else own
    add_environment(checkout, is_current=False)

    with pytest.raises(HeavyJobsEnvironmentError) as error:
        heavy_jobs_python()

    assert f"outdated. Run in {checkout}: {INSTALL_COMMAND}" in str(error.value)
