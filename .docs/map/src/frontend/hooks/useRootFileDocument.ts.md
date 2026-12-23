# `src/frontend/hooks/useRootFileDocument.ts`

Load, edit, save and follow one file the backend serves, through a codec for its text.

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
