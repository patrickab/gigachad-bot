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
| [`DEV_ROOT`](#interface-DEV_ROOT) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:28` |
| [`HOME`](#interface-HOME) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:27` |
| [`PostgresRepositoryStore`](#interface-PostgresRepositoryStore) | class | ×0 | ×0 | The `repositories` rows, host-wide: every user with host access sees the same folders. | `src/lib/threads/repository_index.py:97-134` |
| [`REPOSITORIES_ROOT`](#interface-REPOSITORIES_ROOT) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:26` |
| [`Repository`](#interface-Repository) | class | ×0 | ×0 |  | `src/lib/threads/repository_index.py:34-36` |
| [`RepositoryStore`](#interface-RepositoryStore) | class | ×0 | ×0 |  | `src/lib/threads/repository_index.py:86-94` |
| [`SCAN_DEPTH`](#interface-SCAN_DEPTH) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:29` |
| [`SCAN_SKIP`](#interface-SCAN_SKIP) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:30` |
| [`add`](#interface-add) | function | ×0 | ×0 | Store *folder* (a clone, a mounted or picked folder) without a sweep. | `src/lib/threads/repository_index.py:201-203` |
| [`list_repositories`](#interface-list_repositories) | function | ×0 | ×0 | The stored repositories, scanned first when none are stored (the first start). | `src/lib/threads/repository_index.py:177-179` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/repository_index.py:24` |
| [`repository_name`](#interface-repository_name) | function | ×0 | ×0 | The name `scan_repositories` gives *folder*: plain `&lt;folder>` directly under `~/git` or `~/dev`, else `&lt;path from ~>`,… | `src/lib/threads/repository_index.py:60-65` |
| [`resolve`](#interface-resolve) | function | ×0 | ×0 | The folder of the repository *name*, sweeping once when it is not stored or gone. None for an unknown name. | `src/lib/threads/repository_index.py:182-198` |
| [`scan_repositories`](#interface-scan_repositories) | function | ×0 | ×0 | Walk the disk for where a session may start, by name: every folder directly under `~/git`, every folder directly under… | `src/lib/threads/repository_index.py:68-83` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Scan the disk and store what it holds now. Concurrent sweeps run one after the other. | `src/lib/threads/repository_index.py:156-166` |
| [`sweep_quietly`](#interface-sweep_quietly) | function | ×0 | ×0 | `sweep` for the startup task: a failure is logged, the stored list stays. | `src/lib/threads/repository_index.py:169-174` |
| [`use`](#interface-use) | function | ×0 | ×0 | Read and write *store* from now on, None for the database. | `src/lib/threads/repository_index.py:141-144` |

<a id="interface-DEV_ROOT"></a>

**`DEV_ROOT`** · `src/lib/threads/repository_index.py:28` · constant · ×0 files · ×0 uses

```python
DEV_ROOT
```

<a id="interface-HOME"></a>

**`HOME`** · `src/lib/threads/repository_index.py:27` · constant · ×0 files · ×0 uses

```python
HOME
```

<a id="interface-PostgresRepositoryStore"></a>

**`PostgresRepositoryStore`** · `src/lib/threads/repository_index.py:97-134` · class · ×0 files · ×0 uses

```python
class PostgresRepositoryStore
```

The `repositories` rows, host-wide: every user with host access sees the same folders.

<a id="interface-REPOSITORIES_ROOT"></a>

**`REPOSITORIES_ROOT`** · `src/lib/threads/repository_index.py:26` · constant · ×0 files · ×0 uses

```python
REPOSITORIES_ROOT
```

<a id="interface-Repository"></a>

**`Repository`** · `src/lib/threads/repository_index.py:34-36` · class · ×0 files · ×0 uses

```python
class Repository
```

<a id="interface-RepositoryStore"></a>

**`RepositoryStore`** · `src/lib/threads/repository_index.py:86-94` · class · ×0 files · ×0 uses

```python
class RepositoryStore(Protocol)
```

<a id="interface-SCAN_DEPTH"></a>

**`SCAN_DEPTH`** · `src/lib/threads/repository_index.py:29` · constant · ×0 files · ×0 uses

```python
SCAN_DEPTH
```

<a id="interface-SCAN_SKIP"></a>

**`SCAN_SKIP`** · `src/lib/threads/repository_index.py:30` · constant · ×0 files · ×0 uses

```python
SCAN_SKIP
```

<a id="interface-add"></a>

**`add`** · `src/lib/threads/repository_index.py:201-203` · function · ×0 files · ×0 uses

```python
def add(folder: Path) -> None
```

Store *folder* (a clone, a mounted or picked folder) without a sweep.

<a id="interface-list_repositories"></a>

**`list_repositories`** · `src/lib/threads/repository_index.py:177-179` · function · ×0 files · ×0 uses

```python
def list_repositories() -> list[Repository]
```

The stored repositories, scanned first when none are stored (the first start).

<a id="interface-log"></a>

**`log`** · `src/lib/threads/repository_index.py:24` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-repository_name"></a>

**`repository_name`** · `src/lib/threads/repository_index.py:60-65` · function · ×0 files · ×0 uses

```python
def repository_name(folder: Path) -> str
```

The name `scan_repositories` gives *folder*: plain `<folder>` directly under `~/git` or `~/dev`, else
`<path from ~>`, the absolute path outside `~`.

<a id="interface-resolve"></a>

**`resolve`** · `src/lib/threads/repository_index.py:182-198` · function · ×0 files · ×0 uses

```python
def resolve(name: str) -> Path | None
```

The folder of the repository *name*, sweeping once when it is not stored or gone. None for an unknown name.

An absolute *name* is the folder itself: any existing directory, stored on first use.

<a id="interface-scan_repositories"></a>

**`scan_repositories`** · `src/lib/threads/repository_index.py:68-83` · function · ×0 files · ×0 uses

```python
def scan_repositories() -> list[Repository]
```

Walk the disk for where a session may start, by name: every folder directly under `~/git`, every folder
directly under `~/dev` and every Git checkout found within `SCAN_DEPTH` levels of `~` (names: `repository_name`).

- Takes seconds on a full home folder: requests read the stored list, never this

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/threads/repository_index.py:156-166` · function · ×0 files · ×0 uses

```python
def sweep() -> list[Repository]
```

Scan the disk and store what it holds now. Concurrent sweeps run one after the other.

<a id="interface-sweep_quietly"></a>

**`sweep_quietly`** · `src/lib/threads/repository_index.py:169-174` · function · ×0 files · ×0 uses

```python
def sweep_quietly() -> None
```

`sweep` for the startup task: a failure is logged, the stored list stays.

<a id="interface-use"></a>

**`use`** · `src/lib/threads/repository_index.py:141-144` · function · ×0 files · ×0 uses

```python
def use(store: RepositoryStore | None) -> None
```

Read and write *store* from now on, None for the database.
