# `src/frontend/features/zettelkasten/NoteEditor.tsx`

Edits a note's whole file as text, its YAML header included. Unsaved text outlives the view until the page reloads. A…

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/editor/ConsoleEditor.tsx`](../editor/ConsoleEditor.tsx.md)
- [`src/frontend/features/editor/InsertVisual.tsx`](../editor/InsertVisual.tsx.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](useZettelkasten.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/Note.tsx`](Note.tsx.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](useZettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoteEditor`](#interface-NoteEditor) | function | ×1 | ×1 |  | `src/frontend/features/zettelkasten/NoteEditor.tsx:26-123` |
| [`dropDraft`](#interface-dropDraft) | constant | ×1 | ×1 | A deleted note's draft must go, else it opens in a later note of the same name | `src/frontend/features/zettelkasten/NoteEditor.tsx:20` |
| [`hasDraft`](#interface-hasDraft) | constant | ×1 | ×1 |  | `src/frontend/features/zettelkasten/NoteEditor.tsx:17` |

<a id="interface-NoteEditor"></a>

**`NoteEditor`** · `src/frontend/features/zettelkasten/NoteEditor.tsx:26-123` · function · ×1 files · ×1 uses

```tsx
export function NoteEditor({ name, library, onDone }: { name: string; library: ZettelkastenLibrary; onDone: () => void })
```

<a id="interface-dropDraft"></a>

**`dropDraft`** · `src/frontend/features/zettelkasten/NoteEditor.tsx:20` · constant · ×1 files · ×1 uses

```tsx
export const dropDraft
```

A deleted note's draft must go, else it opens in a later note of the same name

<a id="interface-hasDraft"></a>

**`hasDraft`** · `src/frontend/features/zettelkasten/NoteEditor.tsx:17` · constant · ×1 files · ×1 uses

```tsx
export const hasDraft
```
