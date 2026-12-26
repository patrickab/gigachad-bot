# `conftest.py`

What every test gets without asking, in `tests/` and in the `tests/` folder of a package under `src/lib`.

## Directory

- [`.`](../module-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pytest_collection`](#interface-pytest_collection) | function | ×0 | ×0 | Collect without the garbage collector, and keep what stays loaded out of its later runs. | `conftest.py:26-37` |
| [`scratch_memory_store`](#interface-scratch_memory_store) | function | ×0 | ×0 | A scratch memory store, so no test reads the user's `~/.pi/memory_store`. | `conftest.py:65-70` |
| [`scratch_pi_agent_dir`](#interface-scratch_pi_agent_dir) | function | ×0 | ×0 | A scratch Pi agent dir, so no test writes the user's `~/.pi/agent` (Ollama's `models.json` sync). | `conftest.py:56-61` |
| [`scratch_root`](#interface-scratch_root) | function | ×0 | ×0 | One folder for all scratch folders of a test: `mktemp` lists every folder made before to number the next one. | `conftest.py:41-43` |
| [`scratch_state_home`](#interface-scratch_state_home) | function | ×0 | ×0 | A scratch state home, so registering threads never appends to the real record of created threads. | `conftest.py:47-52` |
| [`worker_database_url`](#interface-worker_database_url) | function | ×0 | ×0 | `POSTGRES_TEST_DATABASE_URL`, or under pytest-xdist a database of the worker's own on the same server… | `conftest.py:74-91` |

<a id="interface-pytest_collection"></a>

**`pytest_collection`** · `conftest.py:26-37` · function · ×0 files · ×0 uses

```python
def pytest_collection() -> Iterator[None]
```

Collect without the garbage collector, and keep what stays loaded out of its later runs.

Collecting only adds modules and test items that live to the end, yet each collector run visits all of them. That is
a quarter of the CPU time of collecting, in every xdist worker.

<a id="interface-scratch_memory_store"></a>

**`scratch_memory_store`** · `conftest.py:65-70` · function · ×0 files · ×0 uses

```python
def scratch_memory_store(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path
```

A scratch memory store, so no test reads the user's `~/.pi/memory_store`.

<a id="interface-scratch_pi_agent_dir"></a>

**`scratch_pi_agent_dir`** · `conftest.py:56-61` · function · ×0 files · ×0 uses

```python
def scratch_pi_agent_dir(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path
```

A scratch Pi agent dir, so no test writes the user's `~/.pi/agent` (Ollama's `models.json` sync).

<a id="interface-scratch_root"></a>

**`scratch_root`** · `conftest.py:41-43` · function · ×0 files · ×0 uses

```python
def scratch_root(tmp_path_factory: pytest.TempPathFactory) -> Path
```

One folder for all scratch folders of a test: `mktemp` lists every folder made before to number the next one.

<a id="interface-scratch_state_home"></a>

**`scratch_state_home`** · `conftest.py:47-52` · function · ×0 files · ×0 uses

```python
def scratch_state_home(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path
```

A scratch state home, so registering threads never appends to the real record of created threads.

<a id="interface-worker_database_url"></a>

**`worker_database_url`** · `conftest.py:74-91` · function · ×0 files · ×0 uses

```python
def worker_database_url() -> Iterator[str | None]
```

`POSTGRES_TEST_DATABASE_URL`, or under pytest-xdist a database of the worker's own on the same server
(`<name>_<worker>`, dropped at the end): workers truncate and listen on it, so they must never share one.
