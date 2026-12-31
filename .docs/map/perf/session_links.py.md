# `perf/session_links.py`

Tells what a session of the factory's agents belonged to: supervisor, wave, plan, workspace and the factory's commit.

## Directory

- [`perf/`](../perf.md)

## Imported by

- [`perf/session_cleanup.py`](session_cleanup.py.md)
- [`perf/tool_calls.py`](tool_calls.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryLinks`](#interface-FactoryLinks) | class | ×2 | ×5 | The factory's records, by the ids and names a session may be found with. | `perf/session_links.py:48-135` |
| [`SessionLinks`](#interface-SessionLinks) | class | ×1 | ×3 | What one session belonged to. | `perf/session_links.py:30-44` |
| [`Record`](#interface-Record) | constant | ×0 | ×0 |  | `perf/session_links.py:21` |

<a id="interface-FactoryLinks"></a>

**`FactoryLinks`** · `perf/session_links.py:48-135` · class · ×2 files · ×5 uses

```python
class FactoryLinks
```

The factory's records, by the ids and names a session may be found with.

<a id="interface-SessionLinks"></a>

**`SessionLinks`** · `perf/session_links.py:30-44` · class · ×1 files · ×3 uses

```python
class SessionLinks
```

What one session belonged to.

<a id="interface-Record"></a>

**`Record`** · `perf/session_links.py:21` · constant · ×0 files · ×0 uses

```python
Record
```
