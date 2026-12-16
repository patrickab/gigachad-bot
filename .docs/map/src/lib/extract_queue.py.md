# `src/lib/extract_queue.py`

Background MinerU extraction queue.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/mineru.py`](mineru.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/attachment_materialize.py`](attachment_materialize.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreParse`](#interface-StoreParse) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:21` |
| [`enqueue`](#interface-enqueue) | function | ×0 | ×0 | Queue a PDF for background extraction, unless these bytes are already queued or extracting. *store* persists the parse. | `src/lib/extract_queue.py:57-62` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:18` |
| [`start`](#interface-start) | function | ×0 | ×0 |  | `src/lib/extract_queue.py:73-76` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/extract_queue.py:79-88` |

<a id="interface-StoreParse"></a>

**`StoreParse`** · `src/lib/extract_queue.py:21` · constant · ×0 files · ×0 uses

```python
StoreParse
```

<a id="interface-enqueue"></a>

**`enqueue`** · `src/lib/extract_queue.py:57-62` · function · ×0 files · ×0 uses

```python
def enqueue(name: str, content: bytes, store: StoreParse) -> None
```

Queue a PDF for background extraction, unless these bytes are already queued or extracting. *store* persists the parse.

<a id="interface-log"></a>

**`log`** · `src/lib/extract_queue.py:18` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/extract_queue.py:73-76` · function · ×0 files · ×0 uses

```python
async def start() -> None
```

<a id="interface-stop"></a>

**`stop`** · `src/lib/extract_queue.py:79-88` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```
