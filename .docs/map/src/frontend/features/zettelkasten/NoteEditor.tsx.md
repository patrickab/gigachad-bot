# `src/frontend/features/zettelkasten/NoteEditor.tsx`

A note's whole file as text, its YAML header included, saved by the button or Ctrl/Cmd+S.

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

- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](Zettelkasten.tsx.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](useZettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoteEditor`](#interface-NoteEditor) | function | ×1 | ×1 |  | `src/frontend/features/zettelkasten/NoteEditor.tsx:31-128` |
| [`dropDraft`](#interface-dropDraft) | constant | ×1 | ×1 |  | `src/frontend/features/zettelkasten/NoteEditor.tsx:24` |
| [`hasDraft`](#interface-hasDraft) | constant | ×1 | ×1 |  | `src/frontend/features/zettelkasten/NoteEditor.tsx:22` |

<a id="interface-NoteEditor"></a>

**`NoteEditor`** · `src/frontend/features/zettelkasten/NoteEditor.tsx:31-128` · function · ×1 files · ×1 uses

```tsx
export function NoteEditor({ name, library, onDone }: { name: string; library: ZettelkastenLibrary; onDone: () => void })
```

<a id="interface-dropDraft"></a>

**`dropDraft`** · `src/frontend/features/zettelkasten/NoteEditor.tsx:24` · constant · ×1 files · ×1 uses

```tsx
export const dropDraft
```

<a id="interface-hasDraft"></a>

**`hasDraft`** · `src/frontend/features/zettelkasten/NoteEditor.tsx:22` · constant · ×1 files · ×1 uses

```tsx
export const hasDraft
```
