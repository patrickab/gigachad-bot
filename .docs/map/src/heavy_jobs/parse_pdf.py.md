# `src/heavy_jobs/parse_pdf.py`

Parses one PDF with MinerU in the heavy jobs' own Python environment.

Consumes:
- The arguments of `mineru-kit parse`

Provides:
- MinerU's parse run, ending the process with its exit code

Facts:
- It exits without the C library's exit handlers, because the graphics driver may still compile shaders in its own threads and crashed on the freed memory after a complete parse

## Directory

- [`src/heavy_jobs/`](../heavy_jobs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parse_pdf`](#interface-parse_pdf) | function | ×0 | ×0 | Run `mineru-kit parse` with this process's arguments, ends the process. | `src/heavy_jobs/parse_pdf.py:14-22` |

<a id="interface-parse_pdf"></a>

**`parse_pdf`** · `src/heavy_jobs/parse_pdf.py:14-22` · function · ×0 files · ×0 uses

```python
def parse_pdf() -> None
```

Run `mineru-kit parse` with this process's arguments, ends the process.
