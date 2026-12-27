"""The manifest of every package of src/lib says what its modules import, no less and no more. The root's names at least
the third-party libraries that src/backend and src/config.py import: servers and plugins are needed there without an import.

- A member is a folder `src/lib/NAME` that `[tool.uv.workspace]` of the root's pyproject.toml names
- What it may import from other packages stands in the package list there (`[tool.importlinter]`), read here, never repeated
- `tests/` of a member is left out: what only tests need belongs to the root's `dev` group
- To enter a member, add its folder to the workspace. A distribution whose name differs from its import, or that no module
  imports, is named in one of the two tables below
"""

import ast
from pathlib import Path
import re
import sys
import tomllib

import pytest

from tests.support.processes import SRC

DISTRIBUTION_OF_IMPORT = {"PIL": "pillow", "psycopg_pool": "psycopg", "yaml": "pyyaml"}
NEEDED_WITHOUT_IMPORT: dict[str, set[str]] = {
    "host_programs": {"ipykernel", "jupyter-server"},
}
"""Per member the distributions its modules need at run time without importing them."""


def normalized(distribution: str) -> str:
    """The name as uv compares it."""
    return re.sub(r"[-_.]+", "-", distribution).lower()


def member_distribution(package: str) -> str:
    return normalized(f"gigachad-{package}")


def declared_distributions(manifest: dict) -> set[str]:
    requirements = manifest["project"].get("dependencies", [])
    return {normalized(re.match(r"[\w.-]+", requirement).group()) for requirement in requirements}


def imported_names(source: str) -> set[str]:
    """The absolute dotted names *source* imports anywhere, under `TYPE_CHECKING` and in functions too."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names |= {f"{node.module}.{alias.name}" for alias in node.names}
    return names


def imported_distributions(module_files: list[Path]) -> set[str]:
    """What *module_files* import. An import from src/lib counts as one of the member it lies in."""
    distributions = set()
    for name in set().union(*(imported_names(path.read_text()) for path in module_files)):
        top, _, below = name.partition(".")
        if top == "lib":
            distributions.add(member_distribution(below.partition(".")[0]))
        elif top not in {"config", "backend", "perf"} and top not in sys.stdlib_module_names:
            distributions.add(normalized(DISTRIBUTION_OF_IMPORT.get(top, top)))
    return distributions


def needed_distributions(package: str, folder: Path) -> set[str]:
    """What the modules in *folder* need."""
    module_files = [path for path in folder.rglob("*.py") if path.relative_to(folder).parts[0] != "tests"]
    needed_without_import = {normalized(name) for name in NEEDED_WITHOUT_IMPORT.get(package, ())}
    return needed_without_import | imported_distributions(module_files) - {member_distribution(package)}


def root_problems(root: Path, manifest: dict) -> list[str]:
    """The libraries src/backend and src/config.py import that the root's *manifest* does not name."""
    imported = imported_distributions([*root.glob("src/backend/**/*.py"), *root.glob("src/config.py")])
    missing = imported - declared_distributions(manifest)
    return [f"the root: src/backend or src/config.py imports {name}, its manifest does not name it" for name in missing]


def member_problems(package: str, folder: Path, packages: dict[str, dict]) -> list[str]:
    manifest = tomllib.loads((folder / "pyproject.toml").read_text())
    declared = declared_distributions(manifest)
    needed = needed_distributions(package, folder)
    forbidden = {member_distribution(name) for name in packages if name not in packages[package]["may_import"]}

    problems = [f"{package}: imports {name}, its manifest does not name it" for name in needed - declared]
    problems += [f"{package}: its manifest names {name}, nothing needs it" for name in declared - needed]
    problems += [f"{package}: its manifest names {name}, its may_import does not" for name in declared & forbidden]
    if manifest["project"]["name"] != member_distribution(package):
        problems.append(f"{package}: its project must be called {member_distribution(package)}")
    if manifest.get("tool", {}).get("uv", {}).get("package") is not False:
        problems.append(f"{package}: needs `package = false`, an installed member makes worktrees import the main checkout")
    return problems


def manifest_problems(root: Path) -> list[str]:
    """What the manifests of the repository at *root* get wrong, sorted."""
    manifest = tomllib.loads((root / "pyproject.toml").read_text())
    uv = manifest["tool"]["uv"]
    contracts = manifest["tool"]["importlinter"]["contracts"]
    packages = next(contract["packages"] for contract in contracts if contract["type"] == "packages")
    members = set(uv["workspace"]["members"])
    folders_with_manifest = {str(path.parent.relative_to(root)) for path in root.glob("src/lib/*/pyproject.toml")}

    problems = root_problems(root, manifest)
    problems += [f"{folder}: a manifest or a workspace entry without the other" for folder in members ^ folders_with_manifest]
    for folder in members & folders_with_manifest:
        package = Path(folder).name
        distribution = member_distribution(package)
        if package not in packages:
            problems.append(f"{package}: not in the package list")
            continue
        if distribution not in declared_distributions(manifest) or uv["sources"].get(distribution) != {"workspace": True}:
            problems.append(f"{package}: the root must depend on {distribution} and give it a workspace source")
        problems += member_problems(package, root / folder, packages)
    return sorted(problems)


def test_the_members_of_this_repository_declare_what_they_import() -> None:
    assert manifest_problems(SRC.parent) == []


ROOT_MANIFEST = """
[project]
dependencies = ["gigachad-base", "gigachad-host-files", "gigachad-other"]
[tool.uv.workspace]
members = ["src/lib/base", "src/lib/host_files", "src/lib/other"]
[tool.uv.sources]
gigachad-base = { workspace = true }
gigachad-host-files = { workspace = true }
gigachad-other = { workspace = true }
[[tool.importlinter.contracts]]
type = "packages"
[tool.importlinter.contracts.packages.base]
may_import = []
[tool.importlinter.contracts.packages.other]
may_import = []
[tool.importlinter.contracts.packages.host_files]
may_import = ["base"]
"""
MODULE = """
from typing import TYPE_CHECKING
import json, config
import lib.host_files.sibling
if TYPE_CHECKING:
    from lib.base import leaf
def read():
    import yaml
    from psycopg_pool import ConnectionPool
"""
RIGHT = ["gigachad-base", "PyYAML>=6", "psycopg[binary,pool]>=3.2"]


def write_manifests(root: Path, host_files_dependencies: list[str]) -> None:
    (root / "pyproject.toml").write_text(ROOT_MANIFEST)
    member_dependencies = {"base": [], "other": [], "host_files": host_files_dependencies}
    for package, names in member_dependencies.items():
        folder = root / "src/lib" / package
        (folder / "tests").mkdir(parents=True)
        project = f'[project]\nname = "{member_distribution(package)}"\ndependencies = {names}\n'
        (folder / "pyproject.toml").write_text(f"{project}[tool.uv]\npackage = false\n")


@pytest.mark.parametrize("importing_file", ["src/config.py", "src/backend/routes/files.py"])
def test_a_library_the_root_imports_and_does_not_name_is_a_problem(tmp_path: Path, importing_file: str) -> None:
    write_manifests(tmp_path, [])
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text(manifest.read_text().replace('"gigachad-other"]', '"gigachad-other", "fastapi>=0.1"]'))
    module = tmp_path / importing_file
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text("import os, config, fastapi\nfrom starlette.types import Scope\nfrom backend import sync\nimport lib.base.leaf")

    assert manifest_problems(tmp_path) == ["the root: src/backend or src/config.py imports starlette, its manifest does not name it"]


@pytest.mark.parametrize(
    ("dependencies", "added_module", "expected"),
    [
        pytest.param(RIGHT, "", [], id="right"),
        pytest.param(
            [RIGHT[0], RIGHT[2]], "", ["host_files: imports pyyaml, its manifest does not name it"], id="third-party import missing"
        ),
        pytest.param(RIGHT[1:], "", ["host_files: imports gigachad-base, its manifest does not name it"], id="member missing"),
        pytest.param(
            [*RIGHT, "gigachad-other"],
            "import lib.other.leaf",
            ["host_files: its manifest names gigachad-other, its may_import does not"],
            id="member not in may_import",
        ),
        pytest.param([*RIGHT, "httpx"], "", ["host_files: its manifest names httpx, nothing needs it"], id="nothing needs it"),
    ],
)
def test_a_manifest_that_differs_from_the_imports_is_a_problem(
    tmp_path: Path, dependencies: list[str], added_module: str, expected: list[str]
) -> None:
    write_manifests(tmp_path, dependencies)
    host_files = tmp_path / "src/lib/host_files"
    (host_files / "module.py").write_text(MODULE)
    (host_files / "added.py").write_text(added_module)
    (host_files / "tests/test_module.py").write_text("import pytest")

    assert manifest_problems(tmp_path) == expected
