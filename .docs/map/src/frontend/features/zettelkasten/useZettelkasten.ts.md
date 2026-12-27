# `src/frontend/features/zettelkasten/useZettelkasten.ts`

Loads the zettelkasten's notes, folders and search hits, keeps them fresh and performs the user's changes.

Consumes:
- The zettelkasten calls of the frontend's data layer
- The undo-delete context

Provides:
- Notes, matches, folders and changes; a delete runs after its undo time

Facts:
- Notes, matches and folders are each polled every 10 s while the page is visible, and again after a change

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](NoteEditor.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/MoveMenu.tsx`](MoveMenu.tsx.md)
- [`src/frontend/features/zettelkasten/Note.tsx`](Note.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](NoteEditor.tsx.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ZettelkastenLibrary`](#interface-ZettelkastenLibrary) | interface | ×3 | ×3 |  | `src/frontend/features/zettelkasten/useZettelkasten.ts:41-60` |
| [`useZettelkasten`](#interface-useZettelkasten) | function | ×2 | ×2 | Every note and folder, and the notes that match `query`: all of them for "". Reads only while `isShown`. | `src/frontend/features/zettelkasten/useZettelkasten.ts:67-110` |
| [`NoteFolder`](#interface-NoteFolder) | interface | ×1 | ×1 | The notes of one folder, "" for the unsorted ones. | `src/frontend/features/zettelkasten/useZettelkasten.ts:36-39` |
| [`byFolder`](#interface-byFolder) | function | ×1 | ×1 | `notes` by folder: the unsorted ones first when there are any, then every folder of `folders` by name. | `src/frontend/features/zettelkasten/useZettelkasten.ts:113-121` |
| [`useRefreshed`](#interface-useRefreshed) | function | ×1 | ×1 | What `read` last answered, read again while `isShown` and when `version` changes; `key` names what it reads. A failure… | `src/frontend/features/zettelkasten/useZettelkasten.ts:22-33` |

<a id="interface-ZettelkastenLibrary"></a>

**`ZettelkastenLibrary`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:41-60` · interface · ×3 files · ×3 uses

```ts
export interface ZettelkastenLibrary
```

<a id="interface-useZettelkasten"></a>

**`useZettelkasten`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:67-110` · function · ×2 files · ×2 uses

```ts
export function useZettelkasten(query: string, isShown: boolean): ZettelkastenLibrary
```

Every note and folder, and the notes that match `query`: all of them for "". Reads only while `isShown`.

<a id="interface-NoteFolder"></a>

**`NoteFolder`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:36-39` · interface · ×1 files · ×1 uses

```ts
export interface NoteFolder
```

The notes of one folder, "" for the unsorted ones.

<a id="interface-byFolder"></a>

**`byFolder`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:113-121` · function · ×1 files · ×1 uses

```ts
export function byFolder(notes: readonly ZettelkastenEntry[], folders: readonly string[]): NoteFolder[]
```

`notes` by folder: the unsorted ones first when there are any, then every folder of `folders` by name.

<a id="interface-useRefreshed"></a>

**`useRefreshed`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:22-33` · function · ×1 files · ×1 uses

```ts
export function useRefreshed<T>(key: string, read: (signal: AbortSignal) => Promise<T>, isShown: boolean, version = 0): { value: T | undefined; error: string | null }
```

What `read` last answered, read again while `isShown` and when `version` changes; `key` names what it reads. A failure keeps the earlier value of the same key.
