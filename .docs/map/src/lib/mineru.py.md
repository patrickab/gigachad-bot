# `src/lib/mineru.py`

The MinerU PDF extraction engine.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/mime.py`](mime.py.md)
- [`src/lib/process_owner.py`](process_owner.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/attachments.py`](attachments.py.md)
- [`src/lib/extract_queue.py`](extract_queue.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cancel_parses`](#interface-cancel_parses) | function | ×1 | ×1 | Set the cancel flag and stop every running parse. | `src/lib/mineru.py:58-63` |
| [`parse_pdf`](#interface-parse_pdf) | function | ×1 | ×1 | Parse a PDF with MinerU into ``(md_path, images_dir)`` under *output_dir*. | `src/lib/mineru.py:124-136` |
| [`reset_cancel`](#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/mineru.py:66-67` |
| [`should_cancel`](#interface-should_cancel) | function | ×1 | ×1 | True once shutdown has requested cancellation of running parses. | `src/lib/mineru.py:70-72` |
| [`PARSE_TIMEOUT_SECONDS`](#interface-PARSE_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/mineru.py:31` |
| [`TIER`](#interface-TIER) | constant | ×0 | ×0 |  | `src/lib/mineru.py:29` |

<a id="interface-cancel_parses"></a>

**`cancel_parses`** · `src/lib/mineru.py:58-63` · function · ×1 files · ×1 uses

```python
def cancel_parses() -> None
```

Set the cancel flag and stop every running parse.

<a id="interface-parse_pdf"></a>

**`parse_pdf`** · `src/lib/mineru.py:124-136` · function · ×1 files · ×1 uses

```python
async def parse_pdf(pdf_path: str | Path, output_dir: str | Path) -> tuple[Path, Path]
```

Parse a PDF with MinerU into ``(md_path, images_dir)`` under *output_dir*.

- Always runs MinerU, the per-user Postgres asset is the only extraction cache
- Images are named ``<stem>-<padded>.<ext>``, the Markdown links them as ``images/<name>``

<a id="interface-reset_cancel"></a>

**`reset_cancel`** · `src/lib/mineru.py:66-67` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

<a id="interface-should_cancel"></a>

**`should_cancel`** · `src/lib/mineru.py:70-72` · function · ×1 files · ×1 uses

```python
def should_cancel() -> bool
```

True once shutdown has requested cancellation of running parses.

<a id="interface-PARSE_TIMEOUT_SECONDS"></a>

**`PARSE_TIMEOUT_SECONDS`** · `src/lib/mineru.py:31` · constant · ×0 files · ×0 uses

```python
PARSE_TIMEOUT_SECONDS
```

<a id="interface-TIER"></a>

**`TIER`** · `src/lib/mineru.py:29` · constant · ×0 files · ×0 uses

```python
TIER
```
