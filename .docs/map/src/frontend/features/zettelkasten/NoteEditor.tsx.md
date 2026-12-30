# `src/frontend/features/zettelkasten/NoteEditor.tsx`

Edits a zettelkasten note's whole file as text and saves it without silently overwriting other changes.

Edited text is kept until saved or cancelled, also when the view is left, but not across a reload. A save is refused when the note changed elsewhere, and the user can then overwrite that change.

Consumes:
- The note's source from the backend and the library's edit action, which is given the text it expects to replace
- The visual picker, to insert plots and diagrams

Provides:
- The editor, saving on the button or Ctrl/Cmd+S
- Whether a note has a draft, and dropping it

Invariants:
- A deleted note's draft has to be dropped, else it opens in a later note of the same name
- The note is marked read before its source is read, as marking changes the file
- A visual that loads after the editor closed is not inserted, which would bring the draft back

State:
- Drafts with the text they replace, by note name, in a module-level map

Facts:
- Saving unchanged text closes without writing
- An insert goes below the cursor's line, or to the end while the cursor is in the YAML header

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/components/content/markdown/insertBlock.ts`](../../components/content/markdown/insertBlock.ts.md)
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
| [`NoteEditor`](#interface-NoteEditor) | function | ×1 | ×1 |  | `src/frontend/features/zettelkasten/NoteEditor.tsx:25-117` |
| [`dropDraft`](#interface-dropDraft) | constant | ×1 | ×1 | A deleted note's draft must go, else it opens in a later note of the same name | `src/frontend/features/zettelkasten/NoteEditor.tsx:21` |
| [`hasDraft`](#interface-hasDraft) | constant | ×1 | ×1 |  | `src/frontend/features/zettelkasten/NoteEditor.tsx:18` |

<a id="interface-NoteEditor"></a>

**`NoteEditor`** · `src/frontend/features/zettelkasten/NoteEditor.tsx:25-117` · function · ×1 files · ×1 uses

```tsx
export function NoteEditor({ name, library, onDone }: { name: string; library: ZettelkastenLibrary; onDone: () => void })
```

<a id="interface-dropDraft"></a>

**`dropDraft`** · `src/frontend/features/zettelkasten/NoteEditor.tsx:21` · constant · ×1 files · ×1 uses

```tsx
export const dropDraft
```

A deleted note's draft must go, else it opens in a later note of the same name

<a id="interface-hasDraft"></a>

**`hasDraft`** · `src/frontend/features/zettelkasten/NoteEditor.tsx:18` · constant · ×1 files · ×1 uses

```tsx
export const hasDraft
```
