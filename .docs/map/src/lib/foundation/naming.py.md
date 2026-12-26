# `src/lib/foundation/naming.py`

Turns titles into short slugs and checks that a name is safe as a single folder or file name.

Provides:
- A lowercase dashed slug of at most 64 characters, with a fallback for empty results
- A guard that raises ValueError for separators, control characters and hidden or relative names

Facts:
- Slugs keep letters of any script and underscores, so they are not limited to ASCII
- Slugs are not unique; callers have to handle collisions

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/backend/routes/latex.py`](../../backend/routes/latex.py.md)
- [`src/lib/content/project_store.py`](../content/project_store.py.md)
- [`src/lib/content/workbench.py`](../content/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`segment`](#interface-segment) | function | ×1 | ×4 | *name* as a single path segment. ValueError for an empty name, a separator, a control character, `.`/`..` or a leading… | `src/lib/foundation/naming.py:13-18` |
| [`slugify`](#interface-slugify) | function | ×1 | ×2 | Lowercase, strip non-alphanumeric, collapse dashes, truncate to 64 chars. | `src/lib/foundation/naming.py:6-10` |

<a id="interface-segment"></a>

**`segment`** · `src/lib/foundation/naming.py:13-18` · function · ×1 files · ×4 uses

```python
def segment(name: str) -> str
```

*name* as a single path segment. ValueError for an empty name, a separator, a control character, `.`/`..` or a leading dot.

<a id="interface-slugify"></a>

**`slugify`** · `src/lib/foundation/naming.py:6-10` · function · ×1 files · ×2 uses

```python
def slugify(text: str, fallback: str = "item") -> str
```

Lowercase, strip non-alphanumeric, collapse dashes, truncate to 64 chars.
