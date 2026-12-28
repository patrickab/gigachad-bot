# `src/lib/threads/repository_index.py`

Keeps the list of folders on the host where a coding session may start.

Walking the home folder takes seconds, so requests read a stored list instead. A background scan at backend start renews it, and a name the list lacks triggers one more scan before it is refused.

Consumes:
- The home folder: folders under ~/git and ~/dev, and Git checkouts up to four levels deep
- The host-wide repositories table

Provides:
- The folder for a repository name or absolute path
- The stored list, scanned first when it is empty
- Adding a cloned, mounted or picked folder without a scan

Invariants:
- Names are unique and derived from the folder's place, since they are the key of the stored list
- A scan keeps stored folders it did not find as long as they still exist on disk and no found folder has the same name

State:
- The repositories table; the active store and the scan lock are module-wide

Facts:
- The list is shared by every user with host access, not kept per user
- Any existing absolute directory is accepted and stored on first use: this is no access check
- An unknown name costs a full disk scan
- Symlinks are skipped, and the scan does not look inside a repository for nested ones; hidden folders are skipped directly under ~/git and ~/dev, while elsewhere only a fixed list of names such as .cache is
- Tests replace the store through the module's own switch

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/storage/postgres_pool.py`](../storage/postgres_pool.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEV_ROOT`](#interface-DEV_ROOT) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:18` |
| [`HOME`](#interface-HOME) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:17` |
| [`PostgresRepositoryStore`](#interface-PostgresRepositoryStore) | class | ×0 | ×0 | The stored repositories, the same for every user. | `src/lib/threads/repository_index.py:85-122` |
| [`REPOSITORIES_ROOT`](#interface-REPOSITORIES_ROOT) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:16` |
| [`Repository`](#interface-Repository) | class | ×0 | ×0 |  | `src/lib/threads/repository_index.py:24-26` |
| [`RepositoryStore`](#interface-RepositoryStore) | class | ×0 | ×0 |  | `src/lib/threads/repository_index.py:74-82` |
| [`SCAN_DEPTH`](#interface-SCAN_DEPTH) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:19` |
| [`SCAN_SKIP`](#interface-SCAN_SKIP) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:20` |
| [`add`](#interface-add) | function | ×0 | ×0 |  | `src/lib/threads/repository_index.py:189-190` |
| [`list_repositories`](#interface-list_repositories) | function | ×0 | ×0 | The stored repositories, after a sweep when there are none. | `src/lib/threads/repository_index.py:165-167` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:14` |
| [`repository_name`](#interface-repository_name) | function | ×0 | ×0 | The folder's own name directly under `~/git` or `~/dev`, else its path from `~`, outside of it the absolute path. | `src/lib/threads/repository_index.py:50-54` |
| [`resolve`](#interface-resolve) | function | ×0 | ×0 | The folder of the repository *name*, None when there is none; an unknown name sweeps first. | `src/lib/threads/repository_index.py:170-186` |
| [`scan_repositories`](#interface-scan_repositories) | function | ×0 | ×0 | Every folder directly under `~/git` and `~/dev` and every Git checkout within `SCAN_DEPTH` levels of `~`. | `src/lib/threads/repository_index.py:57-71` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Scan the disk, store what it holds now and return it. Folders added by hand stay while they exist. | `src/lib/threads/repository_index.py:144-154` |
| [`sweep_quietly`](#interface-sweep_quietly) | function | ×0 | ×0 | `sweep`, a failure only logged. | `src/lib/threads/repository_index.py:157-162` |
| [`use`](#interface-use) | function | ×0 | ×0 | Read and write *store* from now on, None for the database. | `src/lib/threads/repository_index.py:129-132` |

<a id="interface-DEV_ROOT"></a>

**`DEV_ROOT`** · `src/lib/threads/repository_index.py:18` · constant · ×0 files · ×0 uses

```python
DEV_ROOT
```

<a id="interface-HOME"></a>

**`HOME`** · `src/lib/threads/repository_index.py:17` · constant · ×0 files · ×0 uses

```python
HOME
```

<a id="interface-PostgresRepositoryStore"></a>

**`PostgresRepositoryStore`** · `src/lib/threads/repository_index.py:85-122` · class · ×0 files · ×0 uses

```python
class PostgresRepositoryStore
```

The stored repositories, the same for every user.

<a id="interface-REPOSITORIES_ROOT"></a>

**`REPOSITORIES_ROOT`** · `src/lib/threads/repository_index.py:16` · constant · ×0 files · ×0 uses

```python
REPOSITORIES_ROOT
```

<a id="interface-Repository"></a>

**`Repository`** · `src/lib/threads/repository_index.py:24-26` · class · ×0 files · ×0 uses

```python
class Repository
```

<a id="interface-RepositoryStore"></a>

**`RepositoryStore`** · `src/lib/threads/repository_index.py:74-82` · class · ×0 files · ×0 uses

```python
class RepositoryStore(Protocol)
```

<a id="interface-SCAN_DEPTH"></a>

**`SCAN_DEPTH`** · `src/lib/threads/repository_index.py:19` · constant · ×0 files · ×0 uses

```python
SCAN_DEPTH
```

<a id="interface-SCAN_SKIP"></a>

**`SCAN_SKIP`** · `src/lib/threads/repository_index.py:20` · constant · ×0 files · ×0 uses

```python
SCAN_SKIP
```

<a id="interface-add"></a>

**`add`** · `src/lib/threads/repository_index.py:189-190` · function · ×0 files · ×0 uses

```python
def add(folder: Path) -> None
```

<a id="interface-list_repositories"></a>

**`list_repositories`** · `src/lib/threads/repository_index.py:165-167` · function · ×0 files · ×0 uses

```python
def list_repositories() -> list[Repository]
```

The stored repositories, after a sweep when there are none.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/repository_index.py:14` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-repository_name"></a>

**`repository_name`** · `src/lib/threads/repository_index.py:50-54` · function · ×0 files · ×0 uses

```python
def repository_name(folder: Path) -> str
```

The folder's own name directly under `~/git` or `~/dev`, else its path from `~`, outside of it the absolute path.

<a id="interface-resolve"></a>

**`resolve`** · `src/lib/threads/repository_index.py:170-186` · function · ×0 files · ×0 uses

```python
def resolve(name: str) -> Path | None
```

The folder of the repository *name*, None when there is none; an unknown name sweeps first.

An absolute path of any existing folder is a name too and is stored on first use.

<a id="interface-scan_repositories"></a>

**`scan_repositories`** · `src/lib/threads/repository_index.py:57-71` · function · ×0 files · ×0 uses

```python
def scan_repositories() -> list[Repository]
```

Every folder directly under `~/git` and `~/dev` and every Git checkout within `SCAN_DEPTH` levels of `~`.

Takes seconds on a full home folder.

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/threads/repository_index.py:144-154` · function · ×0 files · ×0 uses

```python
def sweep() -> list[Repository]
```

Scan the disk, store what it holds now and return it. Folders added by hand stay while they exist.

<a id="interface-sweep_quietly"></a>

**`sweep_quietly`** · `src/lib/threads/repository_index.py:157-162` · function · ×0 files · ×0 uses

```python
def sweep_quietly() -> None
```

`sweep`, a failure only logged.

<a id="interface-use"></a>

**`use`** · `src/lib/threads/repository_index.py:129-132` · function · ×0 files · ×0 uses

```python
def use(store: RepositoryStore | None) -> None
```

Read and write *store* from now on, None for the database.
