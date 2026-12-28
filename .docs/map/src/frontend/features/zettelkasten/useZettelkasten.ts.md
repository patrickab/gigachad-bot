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
| [`ZettelkastenLibrary`](#interface-ZettelkastenLibrary) | interface | ×3 | ×3 |  | `src/frontend/features/zettelkasten/useZettelkasten.ts:41-58` |
| [`useZettelkasten`](#interface-useZettelkasten) | function | ×2 | ×2 | `query` "" matches every note. Reads only while `isShown`. | `src/frontend/features/zettelkasten/useZettelkasten.ts:65-108` |
| [`NoteFolder`](#interface-NoteFolder) | interface | ×1 | ×1 |  | `src/frontend/features/zettelkasten/useZettelkasten.ts:35-39` |
| [`byFolder`](#interface-byFolder) | function | ×1 | ×1 | The unsorted notes first when there are any, then the folders by name. | `src/frontend/features/zettelkasten/useZettelkasten.ts:111-119` |
| [`useRefreshed`](#interface-useRefreshed) | function | ×1 | ×1 | Polls `read` while `isShown`, at once when `version` changes. A failure keeps the earlier value of the same `key`. | `src/frontend/features/zettelkasten/useZettelkasten.ts:22-33` |

<a id="interface-ZettelkastenLibrary"></a>

**`ZettelkastenLibrary`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:41-58` · interface · ×3 files · ×3 uses

```ts
export interface ZettelkastenLibrary
```

<a id="interface-useZettelkasten"></a>

**`useZettelkasten`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:65-108` · function · ×2 files · ×2 uses

```ts
export function useZettelkasten(query: string, isShown: boolean): ZettelkastenLibrary
```

`query` "" matches every note. Reads only while `isShown`.

<a id="interface-NoteFolder"></a>

**`NoteFolder`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:35-39` · interface · ×1 files · ×1 uses

```ts
export interface NoteFolder
```

<a id="interface-byFolder"></a>

**`byFolder`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:111-119` · function · ×1 files · ×1 uses

```ts
export function byFolder(notes: readonly ZettelkastenEntry[], folders: readonly string[]): NoteFolder[]
```

The unsorted notes first when there are any, then the folders by name.

<a id="interface-useRefreshed"></a>

**`useRefreshed`** · `src/frontend/features/zettelkasten/useZettelkasten.ts:22-33` · function · ×1 files · ×1 uses

```ts
export function useRefreshed<T>(key: string, read: (signal: AbortSignal) => Promise<T>, isShown: boolean, version = 0): { value: T | undefined; error: string | null }
```

Polls `read` while `isShown`, at once when `version` changes. A failure keeps the earlier value of the same `key`.
