# `src/frontend/features/zettelkasten/useZettelkasten.ts`

Loads the zettelkasten's notes, folders and search hits, keeps them fresh and performs the user's changes.

Consumes:
- The zettelkasten calls of the frontend's data layer
- The undo-delete context

Provides:
- Notes, matches, folders and changes; a delete runs after its undo time
- A polling read at the zettelkasten's pace for other views of its data

State:
- A change counter and the set of folders and notes with a change under way, both shared by the hook's instances in the page

Facts:
- Notes, matches and folders are each polled every 10 s while shown and the page is visible, and again after a change
- A folder or note change asked for while another of the same folder or note runs is not made and answers false, without an error text

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](NoteEditor.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](../../hooks/useRefreshed.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/MoveMenu.tsx`](MoveMenu.tsx.md)
- [`src/frontend/features/zettelkasten/Note.tsx`](Note.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](NoteEditor.tsx.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ZettelkastenLibrary`](#interface-ZettelkastenLibrary) | interface | ×3 | ×3 |  | `src/frontend/features/zettelkasten/useZettelkasten.ts:31-48` |
| [`useZettelkasten`](#interface-useZettelkasten) | function | ×2 | ×2 | `query` "" matches every note. Reads only while `isShown`. | `src/frontend/features/zettelkasten/useZettelkasten.ts:68-100` |
| [`NoteFolder`](#interface-NoteFolder) | interface | ×1 | ×1 |  | `src/frontend/features/zettelkasten/useZettelkasten.ts:25-29` |
| [`byFolder`](#interface-byFolder) | function | ×1 | ×1 | The unsorted notes first when there are any, then the folders by name. | `src/frontend/features/zettelkasten/useZettelkasten.ts:103-111` |
| [`useZettelkastenRead`](#interface-useZettelkastenRead) | function | ×1 | ×1 | `useRefreshed` at the zettelkasten's pace: reads while `isShown`, at once when `version` changes. | `src/frontend/features/zettelkasten/useZettelkasten.ts:21-23` |

<a id="interface-ZettelkastenLibrary"></a>

**`ZettelkastenLibrary`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:31-48` · interface · ×3 files · ×3 uses

```ts
export interface ZettelkastenLibrary
```

<a id="interface-useZettelkasten"></a>

**`useZettelkasten`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:68-100` · function · ×2 files · ×2 uses

```ts
export function useZettelkasten(query: string, isShown: boolean): ZettelkastenLibrary
```

`query` "" matches every note. Reads only while `isShown`.

<a id="interface-NoteFolder"></a>

**`NoteFolder`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:25-29` · interface · ×1 files · ×1 uses

```ts
export interface NoteFolder
```

<a id="interface-byFolder"></a>

**`byFolder`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:103-111` · function · ×1 files · ×1 uses

```ts
export function byFolder(notes: readonly ZettelkastenEntry[], folders: readonly string[]): NoteFolder[]
```

The unsorted notes first when there are any, then the folders by name.

<a id="interface-useZettelkastenRead"></a>

**`useZettelkastenRead`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:21-23` · function · ×1 files · ×1 uses

```ts
export function useZettelkastenRead<T>(key: string, read: (signal: AbortSignal) => Promise<T>, isShown: boolean, version: number)
```

`useRefreshed` at the zettelkasten's pace: reads while `isShown`, at once when `version` changes.
