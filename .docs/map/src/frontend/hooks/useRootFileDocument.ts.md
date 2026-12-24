# `src/frontend/hooks/useRootFileDocument.ts`

React hook that loads, edits, saves and follows one backend-served file for an editor

Editors share it so that a failed load does not end in a blank file being saved, and an older save does not land after a newer one. It keeps the edited value beside the last stored one, writes in order, and reloads when an agent, a shell or another device changes the file.

Consumes:
- The data layer's file reads, sync change feed and disk file watch
- A codec turning stored text into the edited value and back, and the caller's write function

Provides:
- The value, whether it has unsaved edits, and a load failure reason such as missing, forbidden or binary
- Queued saves, including one that decides what to write only when its turn comes
- Every followed disk change is offered to editors that merge it themselves, also while there are unsaved edits

Invariants:
- Saves and followed disk reads run one at a time in a single chain, so a slow old write never lands after a newer one and an own write's echo is recognised
- A load failure leaves the value as it was, null before the first load, except a 404 the caller allows to start blank, so no blank document overwrites a stored file
- An outside change replaces the value only while there are no unsaved edits, checked after the read for disk files but before it for stored keys, where an edit made during the read is replaced

State:
- The edited value and unsaved flag live in component state; the last saved value and last disk text live in refs
- The unsaved flag is mirrored in a ref, so a change arriving before the next render still sees an edit

Facts:
- The hook does not load by itself: the caller has to start the first load in an effect
- The codec must be a module constant, as every callback depends on it
- The unsaved flag compares by identity, so an equal but newly created value counts as an edit
- Stored keys follow change events whose key may be only a suffix of the path; absolute paths follow the disk watch
- A failed read of a followed change is ignored silently
- The save that Neovim triggers shows and returns the text as stored, since a store may normalize it

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useFollowFiles.ts`](useFollowFiles.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](../features/notebook/useNotebookFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRootFileDocument`](#interface-useRootFileDocument) | function | ×4 | ×4 | Load, edit and save one file the backend serves, as `codec` reads its text. | `src/frontend/hooks/useRootFileDocument.ts:53-160` |
| [`FileLoadFailure`](#interface-FileLoadFailure) | type | ×3 | ×4 |  | `src/frontend/hooks/useRootFileDocument.ts:10` |
| [`DocumentCodec`](#interface-DocumentCodec) | interface | ×2 | ×2 | Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it. | `src/frontend/hooks/useRootFileDocument.ts:13-16` |
| [`TEXT_CODEC`](#interface-TEXT_CODEC) | constant | ×2 | ×2 | Plain text documents edit the stored text itself. | `src/frontend/hooks/useRootFileDocument.ts:19` |
| [`loadFailureOf`](#interface-loadFailureOf) | function | ×1 | ×1 | Why a failed read of a file could not load it. | `src/frontend/hooks/useRootFileDocument.ts:36-42` |

<a id="interface-useRootFileDocument"></a>

**`useRootFileDocument`** · `src/frontend/hooks/useRootFileDocument.ts:53-160` · function · ×4 files · ×4 uses

```ts
export function useRootFileDocument<T>({ path, codec, write, blankWhenMissing, readBackAfterSave = false, onSaved, onFollowed }: RootFileDocumentOptions<T>)
```

Load, edit and save one file the backend serves, as `codec` reads its text.

- Saves are chained so an earlier slow write can never resolve after, and clobber, a newer one, and a followed disk change is read behind them, so the echo of an own write is recognised
- `dirty` while the value is not the one last loaded or saved
- Follows the file: a change of an absolute `path` on disk (by anyone) and a remote change event of a stored key reload the value only when clean
- The caller starts the first load, `reload()` in an effect
- Any load failure except a tolerated 404 leaves `value` null, so nothing can save a blank document over the stored file

<a id="interface-FileLoadFailure"></a>

**`FileLoadFailure`** · `src/frontend/hooks/useRootFileDocument.ts:10` · type · ×3 files · ×4 uses

```ts
export type FileLoadFailure
```

<a id="interface-DocumentCodec"></a>

**`DocumentCodec`** · `src/frontend/hooks/useRootFileDocument.ts:13-16` · interface · ×2 files · ×2 uses

```ts
export interface DocumentCodec<T>
```

Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it.

<a id="interface-TEXT_CODEC"></a>

**`TEXT_CODEC`** · `src/frontend/hooks/useRootFileDocument.ts:19` · constant · ×2 files · ×2 uses

```ts
export const TEXT_CODEC: DocumentCodec<string>
```

Plain text documents edit the stored text itself.

<a id="interface-loadFailureOf"></a>

**`loadFailureOf`** · `src/frontend/hooks/useRootFileDocument.ts:36-42` · function · ×1 files · ×1 uses

```ts
export function loadFailureOf(error: unknown): FileLoadFailure
```

Why a failed read of a file could not load it.
