"""A committed copy of this working tree in which tests run factory/gates.sh, and the sample tests they plant there."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tests.shell import REPOSITORY, environment_with, fake_command
from tests.support.git import git

# TypeScript outside these folders is emptied in the copy, to save parsing it: no test may expect an import in it.
READ_TYPESCRIPT = (
    "genai-host/",
    "packages/machine-settings/",
    "packages/memory-store/apps/",
    "src/frontend/lib/platform/__tests__/",
)
IMPORT_GRAPH_COMMAND = "packages/memory-store/ts/repo_map/cli.ts"
EMPTY_MODULE = "export {};\n"

PYTEST_SAMPLE = "tests/test_skipping.py"
SKIPPING_PYTEST = """
import pytest

@pytest.fixture
def tool() -> None: pytest.skip("no tool")

def test_runs() -> None: pass
def test_first(tool) -> None: pass
@pytest.mark.parametrize("case", ["a - b"])
def test_second(tool, case) -> None: pass
@pytest.mark.skipif(True, reason="no network")
def test_third() -> None: pass
"""


# Fails in the first run only, with an error between tests, which bun's --retry does not repeat.
FLAKY_TEST = """
import { test } from "bun:test";
import { existsSync, writeFileSync } from "node:fs";
const marker = `${import.meta.dir}/has-run`;
if (!existsSync(marker)) {
  writeFileSync(marker, "");
  throw new Error("first run");
}
test("passes", () => {});
"""
PASSING_BUN = 'import { test } from "bun:test";\ntest("runs", () => {});\n'
# A fake `bun` that notes in the home's `events` which folder got how many workers.
BUN_STUB = """
for argument in "$@"; do [[ $argument != --parallel=* ]] || echo "${PWD##*/} ${argument#*=}" >>"$HOME/events"; done
echo "Ran 1 test across 1 file."
"""


@pytest.fixture(scope="module", name="repository_copy")
def repository_copy_fixture(tmp_path_factory: pytest.TempPathFactory) -> Path:
    copy = tmp_path_factory.mktemp("gates") / "repository"
    # No step reads .docs, half of the repository's files.
    listed_files = ["ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", ".", ":!.docs"]
    for name in git(REPOSITORY, *listed_files).split("\0"):
        source = REPOSITORY / name
        if name and source.is_file():
            (copy / name).parent.mkdir(parents=True, exist_ok=True)
            if source.suffix in {".ts", ".tsx"} and not name.startswith(READ_TYPESCRIPT):
                (copy / name).write_text(EMPTY_MODULE)
            else:
                shutil.copy(source, copy / name)
    (copy / PYTEST_SAMPLE).write_text(SKIPPING_PYTEST)
    git(copy, "init", "-q", "-b", "master")
    git(copy, "add", "-A")
    git(copy, "commit", "-q", "-m", "base")
    (copy / "node_modules").symlink_to(REPOSITORY / "node_modules")
    (copy / ".venv").symlink_to(sys.prefix)
    return copy


def gates_result(repository: Path, *arguments: str, **variables: str) -> subprocess.CompletedProcess[str]:
    """A finished run with an empty home and a Docker without images, so it starts no database."""
    home = repository.parent / "home"
    home.mkdir(exist_ok=True)
    fake_command(home, "docker", "echo 'No such image' >&2; exit 1")
    # The copy's import graph command is emptied. Parse workers and reading the worker count would cost more than they save.
    bun = f"""
        [[ $1 != {IMPORT_GRAPH_COMMAND} ]] || set -- {REPOSITORY}/"$@"
        REPO_MAP_PARSE_WORKERS=0 exec {shutil.which("bun")} "$@"
    """
    if not (home / "bun").exists():  # a test may have put its own there
        fake_command(home, "bun", bun)
    environment = environment_with(home, **{"HOME": str(home), "FACTORY_SLOT_HELD": "1", "FACTORY_TEST_JOBS": "2", **variables})
    command = ["bash", "factory/gates.sh", *arguments]
    return subprocess.run(command, cwd=repository, env=environment, text=True, capture_output=True, check=False)


def undo_changes(repository: Path) -> None:
    git(repository, "checkout", "-q", ".")
    git(repository, "clean", "-fdq")


def run_gates(repository: Path, *arguments: str, **variables: str) -> str:
    """The output of a passing run."""
    run = gates_result(repository, *arguments, **variables)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def run_own_tests(repository: Path, changed: list[str], *options: str, **variables: str) -> subprocess.CompletedProcess[str]:
    """A finished run as at the merge of a wave's task that changed the paths *changed*: it repeats what fails."""
    changed_list = repository.parent / "changed"
    changed_list.write_text("".join(f"{path}\n" for path in changed))
    own_tests = {"FACTORY_OWN_TESTS": "1", "FACTORY_CHANGED": str(changed_list)}
    return gates_result(repository, "--affected", *options, **own_tests, **variables)


def run_events(repository: Path) -> list[str]:
    """What the fake commands of the last run recorded, in order."""
    events = repository.parent / "home/events"
    return events.read_text().splitlines() if events.exists() else []


@pytest.fixture(scope="module", name="passed_run")
def passed_run_fixture(repository_copy: Path) -> str:
    """The output of the run that recorded PYTEST_SAMPLE's pass on the committed files."""
    # A named test is the only step quick enough to really run.
    return run_gates(repository_copy, "--reuse", PYTEST_SAMPLE)


@pytest.fixture(name="sample_package")
def sample_package_fixture(repository_copy: Path) -> Iterator[Path]:
    """A package whose a.test.ts is flaky."""
    package = repository_copy / "packages/sample"
    package.mkdir()
    (package / "package.json").write_text('{"scripts": {\n"test": "bun test"\n}}')
    (package / "a.test.ts").write_text(FLAKY_TEST)
    yield package
    shutil.rmtree(package)


@pytest.fixture(name="genai_host_samples")
def genai_host_samples_fixture(repository_copy: Path) -> Iterator[Path]:
    """A folder of genai-host whose a.test.ts is flaky."""
    samples = repository_copy / "genai-host/samples"
    samples.mkdir()
    (samples / "a.test.ts").write_text(FLAKY_TEST)
    yield samples
    shutil.rmtree(samples)


@contextmanager
def sample_tests(repository: Path, samples: dict[str, str]) -> Iterator[None]:
    """The test files *samples*, by path, and what the frontend's runner needs."""
    frontend_packages = repository / "src/frontend/node_modules"
    frontend_packages.symlink_to(REPOSITORY / "src/frontend/node_modules")
    for path, source in samples.items():
        (repository / path).write_text(source)
    yield
    for path in [frontend_packages, *(repository / sample for sample in samples)]:
        path.unlink()
