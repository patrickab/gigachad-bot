# `src/backend/sync.py`

Fan PostgreSQL change notifications out to per-user subscribers.

## Directory

- [`src/backend/`](../backend.md)

## Imported by

- [`src/backend/routes/canvases.py`](routes/canvases.py.md)
- [`src/backend/routes/sync.py`](routes/sync.py.md)
- [`src/backend/server.py`](server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_change_broker`](#interface-get_change_broker) | function | ×3 | ×4 | Return the process-wide broker shared by every SSE subscriber. | `src/backend/sync.py:137-139` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/backend/sync.py:22` |
| [`ChangeBroker`](#interface-ChangeBroker) | class | ×0 | ×0 | Owns the LISTEN connection and the per-user subscriber queues. | `src/backend/sync.py:46-131` |
| [`QUEUE_MAXSIZE`](#interface-QUEUE_MAXSIZE) | constant | ×0 | ×0 |  | `src/backend/sync.py:26` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/backend/sync.py:32` |

<a id="interface-get_change_broker"></a>

**`get_change_broker`** · `src/backend/sync.py:137-139` · function · ×3 files · ×4 uses

```python
def get_change_broker() -> ChangeBroker
```

Return the process-wide broker shared by every SSE subscriber.

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/backend/sync.py:22` · constant · ×0 files · ×0 uses

```python
CHANNEL
```

<a id="interface-ChangeBroker"></a>

**`ChangeBroker`** · `src/backend/sync.py:46-131` · class · ×0 files · ×0 uses

```python
class ChangeBroker
```

Owns the LISTEN connection and the per-user subscriber queues.

<a id="interface-QUEUE_MAXSIZE"></a>

**`QUEUE_MAXSIZE`** · `src/backend/sync.py:26` · constant · ×0 files · ×0 uses

```python
QUEUE_MAXSIZE
```

<a id="interface-logger"></a>

**`logger`** · `src/backend/sync.py:32` · constant · ×0 files · ×0 uses

```python
logger
```
