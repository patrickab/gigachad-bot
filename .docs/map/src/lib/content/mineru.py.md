# `src/lib/content/mineru.py`

Extracts one PDF to markdown and images with MinerU, on this machine or on the server `MINERU_SERVER_URL` names.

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
| [`parse_pdf`](#interface-parse_pdf) | function | ×1 | ×1 | Parse a PDF into `(md_path, images_dir)` under *output_dir*. | `src/lib/content/mineru.py:50-59` |
| [`PARSE_TIMEOUT_SECONDS`](#interface-PARSE_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/content/mineru.py:16` |
| [`TIER`](#interface-TIER) | constant | ×0 | ×0 |  | `src/lib/content/mineru.py:14` |

<a id="interface-parse_pdf"></a>

**`parse_pdf`** · `src/lib/content/mineru.py:50-59` · function · ×1 files · ×1 uses

```python
async def parse_pdf(pdf_path: str | Path, output_dir: str | Path) -> tuple[Path, Path]
```

Parse a PDF into `(md_path, images_dir)` under *output_dir*.

Images are named `<stem>-<padded number>.<ext>`, the markdown links them as `images/<name>`.

<a id="interface-PARSE_TIMEOUT_SECONDS"></a>

**`PARSE_TIMEOUT_SECONDS`** · `src/lib/content/mineru.py:16` · constant · ×0 files · ×0 uses

```python
PARSE_TIMEOUT_SECONDS
```

<a id="interface-TIER"></a>

**`TIER`** · `src/lib/content/mineru.py:14` · constant · ×0 files · ×0 uses

```python
TIER
```
