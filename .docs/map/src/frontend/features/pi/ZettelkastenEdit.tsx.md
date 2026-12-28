# `src/frontend/features/pi/ZettelkastenEdit.tsx`

Adds a link to the note below a transcript's `edit` or `write` call that changed a zettelkasten note. Importing this…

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
