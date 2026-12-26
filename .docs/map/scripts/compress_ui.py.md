# `scripts/compress_ui.py`

Prepares a freshly built web UI for transfer by writing compressed copies of its files before a deploy serves it.

The production deploy runs it between building the UI and switching to it, with the served build as the former one. Files unchanged since that build keep their time and compressed copies, so browsers that hold them are answered as not modified.

Consumes:
- The `brotli` package in the Python that runs it
- The build folder and, optionally, the former build folder as arguments

Provides:
- A .br and a .gz copy beside each compressible file of at least 1024 bytes, which the backend serves
- Unchanged files keep the former build's modification time and copies

Facts:
- Files are compressed by a thread pool of one thread per core; an error in any thread fails the script
- The tests of redeploy.sh copy this file into their sample repository and run it on every UI build

## Directory

- [`scripts/`](../scripts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `scripts/compress_ui.py:42-46` |

<a id="interface-main"></a>

**`main`** · `scripts/compress_ui.py:42-46` · function · ×0 files · ×0 uses

```python
def main(build: Path, former: Path | None) -> None
```
