# `conftest.py`

What every test gets without asking: a stripped environment, scratch folders and a database per xdist worker.

## Directory

- [`.`](../module-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LONG_FILES`](#interface-LONG_FILES) | constant | ×0 | ×0 |  | `conftest.py:27` |
| [`SPREAD_FILES`](#interface-SPREAD_FILES) | constant | ×0 | ×0 |  | `conftest.py:29-34` |
| [`SpreadingFileScheduling`](#interface-SpreadingFileScheduling) | class | ×0 | ×0 | xdist's `loadfile` distribution, except for `LONG_FILES` and `SPREAD_FILES`. | `conftest.py:37-49` |
| [`pytest_collection`](#interface-pytest_collection) | function | ×0 | ×0 | Collect with the garbage collector off and keep what stays loaded out of its later runs. | `conftest.py:59-67` |
| [`pytest_xdist_make_scheduler`](#interface-pytest_xdist_make_scheduler) | function | ×0 | ×0 | `--dist loadfile` spreads the files that wait; every other distribution stays xdist's own. | `conftest.py:53-55` |
| [`scratch_memory_store`](#interface-scratch_memory_store) | function | ×0 | ×0 | A scratch memory store, so no test reads the user's `~/.pi/memory_store`. | `conftest.py:98-103` |
| [`scratch_pi_agent_dir`](#interface-scratch_pi_agent_dir) | function | ×0 | ×0 | A scratch Pi agent dir, so no test writes the user's `~/.pi/agent` (Ollama's `models.json` sync). | `conftest.py:89-94` |
| [`scratch_root`](#interface-scratch_root) | function | ×0 | ×0 | One folder for all scratch folders of a test, removed with it. | `conftest.py:71-76` |
| [`scratch_state_home`](#interface-scratch_state_home) | function | ×0 | ×0 | A scratch state home, so registering threads never appends to the real record of created threads. | `conftest.py:80-85` |
| [`worker_database_url`](#interface-worker_database_url) | function | ×0 | ×0 | `POSTGRES_TEST_DATABASE_URL`, or under pytest-xdist a temporary database of the worker's own on that server. | `conftest.py:107-124` |

<a id="interface-LONG_FILES"></a>

**`LONG_FILES`** · `conftest.py:27` · constant · ×0 files · ×0 uses

```python
LONG_FILES
```

<a id="interface-SPREAD_FILES"></a>

**`SPREAD_FILES`** · `conftest.py:29-34` · constant · ×0 files · ×0 uses

```python
SPREAD_FILES
```

<a id="interface-SpreadingFileScheduling"></a>

**`SpreadingFileScheduling`** · `conftest.py:37-49` · class · ×0 files · ×0 uses

```python
class SpreadingFileScheduling(LoadFileScheduling)
```

xdist's `loadfile` distribution, except for `LONG_FILES` and `SPREAD_FILES`.

<a id="interface-pytest_collection"></a>

**`pytest_collection`** · `conftest.py:59-67` · function · ×0 files · ×0 uses

```python
def pytest_collection() -> Iterator[None]
```

Collect with the garbage collector off and keep what stays loaded out of its later runs.

<a id="interface-pytest_xdist_make_scheduler"></a>

**`pytest_xdist_make_scheduler`** · `conftest.py:53-55` · function · ×0 files · ×0 uses

```python
def pytest_xdist_make_scheduler(config: pytest.Config, log: "Producer") -> LoadFileScheduling | None
```

`--dist loadfile` spreads the files that wait; every other distribution stays xdist's own.

<a id="interface-scratch_memory_store"></a>

**`scratch_memory_store`** · `conftest.py:98-103` · function · ×0 files · ×0 uses

```python
def scratch_memory_store(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path
```

A scratch memory store, so no test reads the user's `~/.pi/memory_store`.

<a id="interface-scratch_pi_agent_dir"></a>

**`scratch_pi_agent_dir`** · `conftest.py:89-94` · function · ×0 files · ×0 uses

```python
def scratch_pi_agent_dir(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path
```

A scratch Pi agent dir, so no test writes the user's `~/.pi/agent` (Ollama's `models.json` sync).

<a id="interface-scratch_root"></a>

**`scratch_root`** · `conftest.py:71-76` · function · ×0 files · ×0 uses

```python
def scratch_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]
```

One folder for all scratch folders of a test, removed with it.

<a id="interface-scratch_state_home"></a>

**`scratch_state_home`** · `conftest.py:80-85` · function · ×0 files · ×0 uses

```python
def scratch_state_home(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path
```

A scratch state home, so registering threads never appends to the real record of created threads.

<a id="interface-worker_database_url"></a>

**`worker_database_url`** · `conftest.py:107-124` · function · ×0 files · ×0 uses

```python
def worker_database_url() -> Iterator[str | None]
```

`POSTGRES_TEST_DATABASE_URL`, or under pytest-xdist a temporary database of the worker's own on that server.
