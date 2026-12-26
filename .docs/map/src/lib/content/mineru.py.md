# `src/lib/content/mineru.py`

The MinerU PDF extraction engine.

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/heavy_jobs.py`](../foundation/heavy_jobs.py.md)
- [`src/lib/foundation/mime.py`](../foundation/mime.py.md)

## Imported by

- [`src/lib/content/attachments.py`](attachments.py.md)
- [`src/lib/content/extract_queue.py`](extract_queue.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parse_pdf`](#interface-parse_pdf) | function | ×1 | ×1 | Parse a PDF with MinerU into ``(md_path, images_dir)`` under *output_dir*. | `src/lib/content/mineru.py:61-71` |
| [`PARSE_TIMEOUT_SECONDS`](#interface-PARSE_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/content/mineru.py:26` |
| [`TIER`](#interface-TIER) | constant | ×0 | ×0 |  | `src/lib/content/mineru.py:24` |

<a id="interface-parse_pdf"></a>

**`parse_pdf`** · `src/lib/content/mineru.py:61-71` · function · ×1 files · ×1 uses

```python
async def parse_pdf(pdf_path: str | Path, output_dir: str | Path) -> tuple[Path, Path]
```

Parse a PDF with MinerU into ``(md_path, images_dir)`` under *output_dir*.

- Always runs MinerU, the per-user Postgres asset is the only extraction cache
- Images are named ``<stem>-<padded>.<ext>``, the Markdown links them as ``images/<name>``

<a id="interface-PARSE_TIMEOUT_SECONDS"></a>

**`PARSE_TIMEOUT_SECONDS`** · `src/lib/content/mineru.py:26` · constant · ×0 files · ×0 uses

```python
PARSE_TIMEOUT_SECONDS
```

<a id="interface-TIER"></a>

**`TIER`** · `src/lib/content/mineru.py:24` · constant · ×0 files · ×0 uses

```python
TIER
```
