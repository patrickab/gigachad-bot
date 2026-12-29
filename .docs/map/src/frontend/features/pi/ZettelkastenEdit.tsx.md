# `src/frontend/features/pi/ZettelkastenEdit.tsx`

Adds an "Open note" link under a transcript's `edit` or `write` call that changed a zettelkasten note.

Consumes:
- The `path` argument of `edit` and `write` calls, the tool-renderer registry and the zettelkasten note view

Provides:
- The link below the usual row, and the note name of a path

Facts:
- The renderer registers as a side effect of importing the module
- A note is recognised only under `$ZK_ROOT`, `${ZK_ROOT}`, `~/zettelkasten` or a home folder's `zettelkasten`, at most one folder deep and not hidden
- The link appears only after the call finished without error

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../zettelkasten/snapZettelkastenView.tsx.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noteNameAt`](#interface-noteNameAt) | function | ×0 | ×0 | The name of the note at `path`, null for any other file. | `src/frontend/features/pi/ZettelkastenEdit.tsx:13-15` |

<a id="interface-noteNameAt"></a>

**`noteNameAt`** · `src/frontend/features/pi/ZettelkastenEdit.tsx:13-15` · function · ×0 files · ×0 uses

```tsx
export function noteNameAt(path: unknown): string | null
```

The name of the note at `path`, null for any other file.
