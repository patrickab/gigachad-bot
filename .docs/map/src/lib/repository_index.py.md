# `src/lib/repository_index.py`

Scans the home folder for where Pi sessions may start and keeps the host-wide list in the repositories table.

A disk-scan cache (sweep at backend start, add on demand); the Pi tab's repo picker supplies the thread's cwd from here. The scan walks `~/git`, `~/dev` and Git checkouts under `~` itself and never asks pi-host. Not user-scoped and holds no settings.

Consumes:
- The home folder on disk (REPOSITORIES_ROOT, DEV_ROOT, HOME; tests monkeypatch these here)
- repositories table (db/schema/0018)

Provides:
- Repository (name, path) and scan_repositories / repository_name: the disk scan and its naming
- list_repositories, resolve(name), add(folder), sweep, sweep_quietly
- use(store): swap the store in tests

Invariants:
- Requests read the stored list; only sweep walks the disk (a scan takes seconds)
- A sweep keeps added folders that still exist

Facts:
- db/schema/0018_repositories.sql still names pi_host.scan_repositories: schema steps are checksum-protected

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/pi_host.py`](pi_host.py.md)
- [`src/lib/postgres_pool.py`](postgres_pool.py.md)

## Imported by

- [`src/backend/routes/file_roots.py`](../backend/routes/file_roots.py.md)
- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PostgresRepositoryStore`](#interface-PostgresRepositoryStore) | class | ×0 | ×0 | The `repositories` rows, host-wide: every user with host access sees the same folders. | `src/lib/repository_index.py:39-76` |
| [`RepositoryStore`](#interface-RepositoryStore) | class | ×0 | ×0 |  | `src/lib/repository_index.py:28-36` |
| [`add`](#interface-add) | function | ×0 | ×0 | Store *folder* (a clone, a mounted or picked folder) without a sweep. | `src/lib/repository_index.py:143-145` |
| [`list_repositories`](#interface-list_repositories) | function | ×0 | ×0 | The stored repositories, scanned first when none are stored (the first start). | `src/lib/repository_index.py:119-121` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/repository_index.py:25` |
| [`resolve`](#interface-resolve) | function | ×0 | ×0 | The folder of the repository *name*, sweeping once when it is not stored or gone. None for an unknown name. | `src/lib/repository_index.py:124-140` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Scan the disk and store what it holds now. Concurrent sweeps run one after the other. | `src/lib/repository_index.py:98-108` |
| [`sweep_quietly`](#interface-sweep_quietly) | function | ×0 | ×0 | `sweep` for the startup task: a failure is logged, the stored list stays. | `src/lib/repository_index.py:111-116` |
| [`use`](#interface-use) | function | ×0 | ×0 | Read and write *store* from now on, None for the database. | `src/lib/repository_index.py:83-86` |

<a id="interface-PostgresRepositoryStore"></a>

**`PostgresRepositoryStore`** · `src/lib/repository_index.py:39-76` · class · ×0 files · ×0 uses

```python
class PostgresRepositoryStore
```

The `repositories` rows, host-wide: every user with host access sees the same folders.

<a id="interface-RepositoryStore"></a>

**`RepositoryStore`** · `src/lib/repository_index.py:28-36` · class · ×0 files · ×0 uses

```python
class RepositoryStore(Protocol)
```

<a id="interface-add"></a>

**`add`** · `src/lib/repository_index.py:143-145` · function · ×0 files · ×0 uses

```python
def add(folder: Path) -> None
```

Store *folder* (a clone, a mounted or picked folder) without a sweep.

<a id="interface-list_repositories"></a>

**`list_repositories`** · `src/lib/repository_index.py:119-121` · function · ×0 files · ×0 uses

```python
def list_repositories() -> list[Repository]
```

The stored repositories, scanned first when none are stored (the first start).

<a id="interface-log"></a>

**`log`** · `src/lib/repository_index.py:25` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-resolve"></a>

**`resolve`** · `src/lib/repository_index.py:124-140` · function · ×0 files · ×0 uses

```python
def resolve(name: str) -> Path | None
```

The folder of the repository *name*, sweeping once when it is not stored or gone. None for an unknown name.

An absolute *name* is the folder itself: any existing directory, stored on first use.

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/repository_index.py:98-108` · function · ×0 files · ×0 uses

```python
def sweep() -> list[Repository]
```

Scan the disk and store what it holds now. Concurrent sweeps run one after the other.

<a id="interface-sweep_quietly"></a>

**`sweep_quietly`** · `src/lib/repository_index.py:111-116` · function · ×0 files · ×0 uses

```python
def sweep_quietly() -> None
```

`sweep` for the startup task: a failure is logged, the stored list stays.

<a id="interface-use"></a>

**`use`** · `src/lib/repository_index.py:83-86` · function · ×0 files · ×0 uses

```python
def use(store: RepositoryStore | None) -> None
```

Read and write *store* from now on, None for the database.
