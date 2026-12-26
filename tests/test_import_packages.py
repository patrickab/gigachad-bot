"""What the list of packages allows and refuses (factory/import_packages.py).

Each case is a small tree of `lib`, `backend` and `config` with a list in its pyproject.toml, judged by a real run of
import-linter. `lib` is a namespace as in this repository: no `__init__.py`, neither do the folders of packages have one.
"""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.shell import REPOSITORY

SETTINGS = """
[tool.importlinter]
root_packages = ["lib", "backend"]
include_external_packages = true
exclude_type_checking_imports = true
contract_types = ["packages: factory.import_packages.PackagesContract"]

[[tool.importlinter.contracts]]
name = "packages of src/lib"
type = "packages"
"""

# `chats` may use the interface of `storage`. The modules of FLAT lie directly in src/lib, those of MOVED in the folder of
# their package.
FLAT = {"chat": "lib.chat", "chat_rules": "lib.chat_rules", "store": "lib.store", "tables": "lib.tables"}
MOVED = {
    "chat": "lib.chats.chat",
    "chat_rules": "lib.chats.chat_rules",
    "store": "lib.storage.store",
    "tables": "lib.storage.tables",
}
LIST = """
[tool.importlinter.contracts.packages.chats]
interface = ["{chat}"]
internal = ["{chat_rules}"]
may_import = ["storage"]

[tool.importlinter.contracts.packages.storage]
interface = ["{store}"]
internal = ["{tables}"]
may_import = []
uses_config = true
"""
ALLOWED_SOURCES = {
    "{chat}": "import {chat_rules}\nimport {store}\n",
    "{chat_rules}": "",
    "{store}": "import config\nimport {tables}\n",
    "{tables}": "",
    "backend.server": "import config\nimport {chat}\n",
}

both_layouts = pytest.mark.parametrize("names", [FLAT, MOVED], ids=["flat", "moved"])


def write_module(tree: Path, module: str, source: str) -> None:
    path = tree / "src" / f"{module.replace('.', '/')}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def check_tree(tree: Path, names: dict[str, str], package_list: str = LIST, **added_sources: str) -> tuple[bool, list[str]]:
    """Whether import-linter accepts the allowed tree with *package_list* and *added_sources*, and the problems it names."""
    (tree / "src/backend").mkdir(parents=True)
    (tree / "src/backend/__init__.py").touch()
    (tree / "src/config.py").touch()
    for module, source in (ALLOWED_SOURCES | added_sources).items():
        write_module(tree, module.format_map(names), source.format_map(names))
    (tree / "pyproject.toml").write_text(SETTINGS + package_list.format_map(names))

    run = subprocess.run(
        [sys.executable, "-c", "from importlinter.cli import lint_imports_command; lint_imports_command()", "--no-cache"],
        cwd=tree,
        env={**os.environ, "PYTHONPATH": f"src:{REPOSITORY}", "COLUMNS": "500"},
        text=True,
        capture_output=True,
        check=False,
    )
    is_judged = "packages of src/lib KEPT" in run.stdout or "packages of src/lib BROKEN" in run.stdout
    assert is_judged, run.stdout + run.stderr
    return run.returncode == 0, [line for line in run.stdout.splitlines() if line.startswith("- ")]


@both_layouts
def test_allowed_imports_pass(tmp_path, names) -> None:
    assert check_tree(tmp_path, names) == (True, [])


@both_layouts
@pytest.mark.parametrize(
    ("importer", "imported"),
    [
        pytest.param("{chat}", "{tables}", id="internal module of another package"),
        pytest.param("{tables}", "{chat}", id="package that may_import does not name"),
        pytest.param("{chat}", "config", id="config without uses_config"),
        pytest.param("backend.server", "{tables}", id="internal module by backend"),
    ],
)
def test_a_refused_import_is_named_with_both_modules(tmp_path, names, importer, imported) -> None:
    is_accepted, problems = check_tree(tmp_path, names, **{importer: f"import {imported}\n"})

    assert not is_accepted
    [problem] = problems
    assert problem.startswith(f"- {importer} -> {imported} (l.1): ".format_map(names))


@both_layouts
@pytest.mark.parametrize(
    ("listed", "changed", "named"),
    [
        pytest.param('internal = ["{tables}"]', "", "{tables}", id="module no entry names"),
        pytest.param('internal = ["{tables}"]', 'internal = ["{tables}", "{chat}"]', "{chat}", id="module two entries name"),
        pytest.param('internal = ["{tables}"]', 'internal = ["{tables}", "lib.gone"]', "lib.gone", id="missing module"),
        pytest.param('may_import = ["storage"]', 'may_import = ["storage", "unknown"]', "unknown", id="unknown package"),
        pytest.param("may_import = []", 'may_import = ["chats"]', "chats -> storage -> chats", id="cycle"),
    ],
)
def test_a_wrong_list_is_refused(tmp_path, names, listed, changed, named) -> None:
    assert listed in LIST

    is_accepted, problems = check_tree(tmp_path, names, LIST.replace(listed, changed))

    assert not is_accepted
    [problem] = problems
    assert named.format_map(names) in problem


@pytest.mark.parametrize(
    "added_sources",
    [
        pytest.param({"lib.chats.added": ""}, id="in a folder without __init__.py"),
        pytest.param({"lib.chats.added": "", "lib.chats.__init__": ""}, id="in a folder with __init__.py"),
        # import-linter's graph leaves this folder out.
        pytest.param({"lib.chats.__init__": "", "lib.chats.deeper.added": ""}, id="below, without __init__.py"),
    ],
)
def test_a_new_module_of_a_moved_package_needs_an_entry(tmp_path, added_sources) -> None:
    added = next(module for module in added_sources if module.endswith("added"))

    is_accepted, problems = check_tree(tmp_path, MOVED, **added_sources)

    assert not is_accepted
    assert problems[0].startswith(f"- {added}: in no package")


def test_the_init_of_a_package_folder_is_judged_as_part_of_the_package(tmp_path) -> None:
    is_accepted, problems = check_tree(tmp_path, MOVED, **{"lib.storage.__init__": "import lib.chats.chat\n"})

    assert not is_accepted
    assert problems[0].startswith("- lib.storage -> lib.chats.chat (l.1): ")


def test_tests_in_a_package_folder_need_no_entry_and_may_import_anything(tmp_path) -> None:
    assert check_tree(tmp_path, MOVED, **{"lib.chats.tests.test_chat": "import lib.storage.tables\n"}) == (True, [])
