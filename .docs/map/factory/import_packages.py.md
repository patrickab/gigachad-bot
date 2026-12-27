# `factory/import_packages.py`

Custom import rule that checks the Python library's packages only import what their declared list allows.

Consumes:
- The package list in pyproject.toml under import-linter's configuration
- The modules as files below src/lib, and import-linter's import graph

Provides:
- The contract type `packages`: unlisted modules, unread folders, cycles in may_import, non-interface imports and forbidden package imports each become one problem line starting with `- `

Facts:
- It is run by `check_python_imports` in factory/gates.sh, whose summary finds its problems by the leading `- `
- `lib` importing `backend` is checked by another contract, not here

## Directory

- [`factory/`](../factory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`APP`](#interface-APP) | constant | ×0 | ×0 |  | `factory/import_packages.py:24` |
| [`CONFIG`](#interface-CONFIG) | constant | ×0 | ×0 |  | `factory/import_packages.py:25` |
| [`LIBRARY`](#interface-LIBRARY) | constant | ×0 | ×0 |  | `factory/import_packages.py:23` |
| [`Package`](#interface-Package) | class | ×0 | ×0 | One entry of the list, its fields named as in pyproject.toml. | `factory/import_packages.py:30-47` |
| [`PackagesContract`](#interface-PackagesContract) | class | ×0 | ×0 |  | `factory/import_packages.py:68-85` |
| [`PackagesField`](#interface-PackagesField) | class | ×0 | ×0 |  | `factory/import_packages.py:50-65` |
| [`TESTS_FOLDER`](#interface-TESTS_FOLDER) | constant | ×0 | ×0 |  | `factory/import_packages.py:26` |
| [`describe_import`](#interface-describe_import) | function | ×0 | ×0 |  | `factory/import_packages.py:192-195` |
| [`import_problems`](#interface-import_problems) | function | ×0 | ×0 | The imports the list does not allow. A module without exactly one package is left to `module_problems`. | `factory/import_packages.py:145-175` |
| [`is_folder`](#interface-is_folder) | function | ×0 | ×0 |  | `factory/import_packages.py:178-179` |
| [`is_package_folder`](#interface-is_package_folder) | function | ×0 | ×0 |  | `factory/import_packages.py:182-183` |
| [`is_test`](#interface-is_test) | function | ×0 | ×0 | Whether *module* lies in the `tests` folder of a package's own folder. | `factory/import_packages.py:186-189` |
| [`library_source_files`](#interface-library_source_files) | function | ×0 | ×0 | The file of every module of `lib`, but not of `lib` itself. | `factory/import_packages.py:88-98` |
| [`list_problems`](#interface-list_problems) | function | ×0 | ×0 | What the list contradicts by itself. | `factory/import_packages.py:110-124` |
| [`module_problems`](#interface-module_problems) | function | ×0 | ×0 | Where the list and the modules in src/lib differ. | `factory/import_packages.py:127-142` |
| [`packages_naming_modules`](#interface-packages_naming_modules) | function | ×0 | ×0 | Per module of the list the packages that name it, one name for each time. | `factory/import_packages.py:101-107` |

<a id="interface-APP"></a>

**`APP`** · `factory/import_packages.py:24` · constant · ×0 files · ×0 uses

```python
APP
```

<a id="interface-CONFIG"></a>

**`CONFIG`** · `factory/import_packages.py:25` · constant · ×0 files · ×0 uses

```python
CONFIG
```

<a id="interface-LIBRARY"></a>

**`LIBRARY`** · `factory/import_packages.py:23` · constant · ×0 files · ×0 uses

```python
LIBRARY
```

<a id="interface-Package"></a>

**`Package`** · `factory/import_packages.py:30-47` · class · ×0 files · ×0 uses

```python
class Package
```

One entry of the list, its fields named as in pyproject.toml.

<a id="interface-PackagesContract"></a>

**`PackagesContract`** · `factory/import_packages.py:68-85` · class · ×0 files · ×0 uses

```python
class PackagesContract(Contract)
```

<a id="interface-PackagesField"></a>

**`PackagesField`** · `factory/import_packages.py:50-65` · class · ×0 files · ×0 uses

```python
class PackagesField(fields.Field[dict[str, Package]])
```

<a id="interface-TESTS_FOLDER"></a>

**`TESTS_FOLDER`** · `factory/import_packages.py:26` · constant · ×0 files · ×0 uses

```python
TESTS_FOLDER
```

<a id="interface-describe_import"></a>

**`describe_import`** · `factory/import_packages.py:192-195` · function · ×0 files · ×0 uses

```python
def describe_import(graph: ImportGraph, importer: str, imported: str) -> str
```

<a id="interface-import_problems"></a>

**`import_problems`** · `factory/import_packages.py:145-175` · function · ×0 files · ×0 uses

```python
def import_problems(packages: dict[str, Package], source_files: dict[str, Path], graph: ImportGraph) -> Iterator[str]
```

The imports the list does not allow. A module without exactly one package is left to `module_problems`.

<a id="interface-is_folder"></a>

**`is_folder`** · `factory/import_packages.py:178-179` · function · ×0 files · ×0 uses

```python
def is_folder(path: Path | None) -> bool
```

<a id="interface-is_package_folder"></a>

**`is_package_folder`** · `factory/import_packages.py:182-183` · function · ×0 files · ×0 uses

```python
def is_package_folder(module: str, path: Path, packages: dict[str, Package]) -> bool
```

<a id="interface-is_test"></a>

**`is_test`** · `factory/import_packages.py:186-189` · function · ×0 files · ×0 uses

```python
def is_test(module: str, packages: dict[str, Package]) -> bool
```

Whether *module* lies in the `tests` folder of a package's own folder.

<a id="interface-library_source_files"></a>

**`library_source_files`** · `factory/import_packages.py:88-98` · function · ×0 files · ×0 uses

```python
def library_source_files() -> dict[str, Path]
```

The file of every module of `lib`, but not of `lib` itself.

<a id="interface-list_problems"></a>

**`list_problems`** · `factory/import_packages.py:110-124` · function · ×0 files · ×0 uses

```python
def list_problems(packages: dict[str, Package]) -> Iterator[str]
```

What the list contradicts by itself.

<a id="interface-module_problems"></a>

**`module_problems`** · `factory/import_packages.py:127-142` · function · ×0 files · ×0 uses

```python
def module_problems(packages: dict[str, Package], source_files: dict[str, Path], read_modules: set[str]) -> Iterator[str]
```

Where the list and the modules in src/lib differ.

<a id="interface-packages_naming_modules"></a>

**`packages_naming_modules`** · `factory/import_packages.py:101-107` · function · ×0 files · ×0 uses

```python
def packages_naming_modules(packages: dict[str, Package]) -> dict[str, list[str]]
```

Per module of the list the packages that name it, one name for each time.
