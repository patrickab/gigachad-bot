# `src/lib/content/mineru.py`

Turns a PDF into markdown and images with the MinerU parser, run locally or against a remote server.

Consumes:
- The heavy job `parse_pdf.py`, which writes a zip holding `markdown.md` and images
- `MINERU_SERVER_URL` from the app's config: when set, the job gets it as `--remote-url`

Provides:
- `(md_path, images_dir)` under the output folder, images named `<stem>-<number>` in reading order and linked as `images/<name>`

Facts:
- The `standard` tier is used because `basic` lacks the vision-language model, which makes it slower and less exact on formulas
- A parse is limited to one hour, since a hung one would block every PDF waiting in the background
- Only images that the markdown links and the zip holds are written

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
