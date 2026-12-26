"""The import-linter contract type `packages`: checks src/lib against the list of its packages in pyproject.toml.

- Started by `check_python_imports` in factory/gates.sh, with the repository root as working directory
- The list holds the borders: a package's `interface` and `internal` modules, the packages it `may_import` and whether it
  `uses_config`. A listed name stands for that module alone, never for those below it
- The modules come from the folder, not from import-linter's graph: the graph silently leaves out some folders without an
  `__init__.py`, whose modules would go unnoticed
- `lib` never importing `backend` is not checked here: the `layers` contract in pyproject.toml does that
- Every problem is one line that starts with `- `, by which `summary` in factory/gates.sh finds it
- The message texts avoid square brackets, which import-linter's output reads as markup
"""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from importlib.util import find_spec
from pathlib import Path

from grimp import ImportGraph
from importlinter import Contract, ContractCheck, fields, output

LIBRARY = "lib"
APP = "backend"
CONFIG = "config"
TESTS_FOLDER = "tests"


@dataclass(frozen=True, kw_only=True)
class Package:
    """One entry of the list, its fields named as in pyproject.toml."""

    interface: list[str]
    may_import: list[str]
    internal: list[str] = field(default_factory=list)
    uses_config: bool = False

    def __post_init__(self) -> None:
        for names in (self.interface, self.internal, self.may_import):
            if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
                raise TypeError("interface, internal and may_import must be lists of names")
        if not isinstance(self.uses_config, bool):
            raise TypeError("uses_config must be true or false")

    @property
    def modules(self) -> list[str]:
        return self.interface + self.internal


class PackagesField(fields.Field[dict[str, Package]]):
    def parse(self, raw_data: object) -> dict[str, Package]:
        if not isinstance(raw_data, Mapping):
            raise fields.ValidationError("expected one table per package")
        return {name: self._parse_package(name, table) for name, table in raw_data.items()}

    @staticmethod
    def _parse_package(name: str, table: object) -> Package:
        if not name.isidentifier() or name != name.lower():
            raise fields.ValidationError(f"{name}: a package's name must be a lowercase Python identifier")
        if not isinstance(table, Mapping):
            raise fields.ValidationError(f"{name}: expected a table")
        try:
            return Package(**table)
        except TypeError as error:
            raise fields.ValidationError(f"{name}: {error}") from error


class PackagesContract(Contract):
    type_name = "packages"

    packages = PackagesField()

    def check(self, graph: ImportGraph, verbose: bool) -> ContractCheck:  # noqa: ARG002 - import-linter passes it by name
        source_files = library_source_files()
        problems = [
            *list_problems(self.packages),
            *module_problems(self.packages, source_files, graph.modules),
            *import_problems(self.packages, source_files, graph),
        ]
        return ContractCheck(kept=not problems, metadata={"problems": problems})

    def render_broken_contract(self, check: ContractCheck) -> None:
        for problem in check.metadata["problems"]:
            output.print_error(f"- {problem}", bold=False)
        output.new_line()


def library_source_files() -> dict[str, Path]:
    """The file of every module of `lib`, but not of `lib` itself."""
    source_files = {}
    for folder in find_spec(LIBRARY).submodule_search_locations:
        for path in Path(folder).rglob("*.py"):
            parts = path.relative_to(folder).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            if parts:
                source_files[".".join((LIBRARY, *parts))] = path
    return source_files


def packages_naming_modules(packages: dict[str, Package]) -> dict[str, list[str]]:
    """Per module of the list the packages that name it, one name for each time."""
    naming_packages = defaultdict(list)
    for name, package in packages.items():
        for module in package.modules:
            naming_packages[module].append(name)
    return naming_packages


def list_problems(packages: dict[str, Package]) -> Iterator[str]:
    """What the list contradicts by itself."""
    for name, package in packages.items():
        for imported_name in package.may_import:
            if imported_name not in packages:
                yield f"package {name}: may_import names {imported_name}, which is no package; correct or remove the name"
        for module in package.interface:
            if module.rpartition(".")[2].startswith("_"):
                yield f"{module}: a name with a leading underscore is no interface; move it to internal of package {name}"
    try:
        TopologicalSorter({name: package.may_import for name, package in packages.items()}).prepare()
    except CycleError as error:
        # The error lists each package before the one that imports it.
        cycle = " -> ".join(reversed(error.args[1]))
        yield f"may_import forms a cycle: {cycle}; remove one of these names from may_import or merge the packages"


def module_problems(packages: dict[str, Package], source_files: dict[str, Path], read_modules: set[str]) -> Iterator[str]:
    """Where the list and the modules in src/lib differ."""
    naming_packages = packages_naming_modules(packages)
    for module, names in naming_packages.items():
        if len(names) > 1:
            yield f"{module}: named {len(names)} times, by {' and '.join(names)}; keep it in one place of one package"
        if module not in source_files:
            yield f"{module}: no such module, but package {names[0]} names it; correct or remove the name"

    for module, path in sorted(source_files.items()):
        if is_package_folder(module, path, packages) or is_test(module, packages):
            continue
        if module not in naming_packages:
            yield f"{module}: in no package; add it to interface or internal of one"
        if module not in read_modules:
            yield f"{module}: import-linter does not read its imports; add an __init__.py to its folder {path.parent.name}"


def import_problems(packages: dict[str, Package], source_files: dict[str, Path], graph: ImportGraph) -> Iterator[str]:
    """The imports the list does not allow. A module without exactly one package is left to `module_problems`."""
    package_folders = {
        f"{LIBRARY}.{name}": name for name in packages if is_folder(source_files.get(f"{LIBRARY}.{name}"))
    }
    listed_modules = {module: names[0] for module, names in packages_naming_modules(packages).items() if len(names) == 1}
    package_of = package_folders | listed_modules
    interface = {module for package in packages.values() for module in package.interface}

    for importer in sorted(graph.modules):
        is_app = importer == APP or importer.startswith(f"{APP}.")
        importing_name = package_of.get(importer)
        if not is_app and importing_name is None:
            continue
        for imported in sorted(graph.find_modules_directly_imported_by(importer)):
            import_text = describe_import(graph, importer, imported)
            if imported == CONFIG and not is_app and not packages[importing_name].uses_config:
                yield f"{import_text}: package {importing_name} does not use config; remove the import or set uses_config = true"
            imported_name = package_of.get(imported)
            if imported_name is None or imported_name == importing_name:
                continue
            if imported not in interface:
                yield (
                    f"{import_text}: not interface of package {imported_name}; "
                    f"import a module of its interface or move {imported} there"
                )
            if not is_app and imported_name not in packages[importing_name].may_import:
                yield (
                    f"{import_text}: package {importing_name} may not import package {imported_name}; "
                    f"remove the import or add {imported_name} to its may_import"
                )


def is_folder(path: Path | None) -> bool:
    return path is not None and path.name == "__init__.py"


def is_package_folder(module: str, path: Path, packages: dict[str, Package]) -> bool:
    return is_folder(path) and module.removeprefix(f"{LIBRARY}.") in packages


def is_test(module: str, packages: dict[str, Package]) -> bool:
    """Whether *module* lies in the `tests` folder of a package's own folder."""
    _, folder, *below = module.split(".")
    return folder in packages and below[:1] == [TESTS_FOLDER]


def describe_import(graph: ImportGraph, importer: str, imported: str) -> str:
    details = graph.get_import_details(importer=importer, imported=imported)
    lines = ", ".join(f"l.{line}" for line in sorted({detail["line_number"] for detail in details}))
    return f"{importer} -> {imported} ({lines})"
