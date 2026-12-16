# `src/lib/mineru.py`

The MinerU PDF extraction engine.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/mime.py`](mime.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/attachments.py`](attachments.py.md)
- [`src/lib/extract_queue.py`](extract_queue.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`kill_all_mineru_servers`](#interface-kill_all_mineru_servers) | function | ×1 | ×1 | Set the cancel flag and stop every registered server. | `src/lib/mineru.py:34-44` |
| [`parse_pdf`](#interface-parse_pdf) | function | ×1 | ×1 | Parse a PDF with MinerU into ``(md_path, images_dir)`` under *output_dir*. | `src/lib/mineru.py:56-148` |
| [`reset_cancel`](#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/mineru.py:47-48` |
| [`should_cancel`](#interface-should_cancel) | function | ×1 | ×1 | True once shutdown has requested cancellation of running parses. | `src/lib/mineru.py:51-53` |
| [`MineruUnavailable`](#interface-MineruUnavailable) | class | ×0 | ×0 | MinerU cannot run in this process, the message says what to configure. | `src/lib/mineru.py:25-26` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/mineru.py:22` |

<a id="interface-kill_all_mineru_servers"></a>

**`kill_all_mineru_servers`** · `src/lib/mineru.py:34-44` · function · ×1 files · ×1 uses

```python
def kill_all_mineru_servers() -> None
```

Set the cancel flag and stop every registered server.

<a id="interface-parse_pdf"></a>

**`parse_pdf`** · `src/lib/mineru.py:56-148` · function · ×1 files · ×1 uses

```python
async def parse_pdf(pdf_path: str | Path, output_dir: str | Path) -> tuple[Path, Path]
```

Parse a PDF with MinerU into ``(md_path, images_dir)`` under *output_dir*.

- Always runs MinerU, the per-user Postgres asset is the only extraction cache
- Images are renamed ``<stem>-<padded>.<ext>`` and markdown links rewritten to ``images/``

<a id="interface-reset_cancel"></a>

**`reset_cancel`** · `src/lib/mineru.py:47-48` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

<a id="interface-should_cancel"></a>

**`should_cancel`** · `src/lib/mineru.py:51-53` · function · ×1 files · ×1 uses

```python
def should_cancel() -> bool
```

True once shutdown has requested cancellation of running parses.

<a id="interface-MineruUnavailable"></a>

**`MineruUnavailable`** · `src/lib/mineru.py:25-26` · class · ×0 files · ×0 uses

```python
class MineruUnavailable(RuntimeError)
```

MinerU cannot run in this process, the message says what to configure.

<a id="interface-log"></a>

**`log`** · `src/lib/mineru.py:22` · constant · ×0 files · ×0 uses

```python
log
```
