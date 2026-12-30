# `src/frontend/hooks/useRootFileDocument.ts`

React hook that loads, edits, saves and follows one backend-served file for an editor

Editors share it so that a failed load does not end in a blank file being saved, and an older save does not land after a newer one. It keeps the edited value beside the last stored one, writes in order, and shows the new text when an agent, a shell, another device or another view of this device changes the file.

Consumes:
- The data layer's file reads, and the file following hook for changes of disk files and stored documents alike
- A codec turning stored text into the edited value and back, and the caller's write function, which gets the text the edit was made from and may answer what was stored instead

Provides:
- The value and a load failure reason such as missing, forbidden or binary
- Queued saves, including one that decides what to write only when its turn comes
- A followed change whose text differs from the one last read or written is offered to editors that merge it themselves, also while there are unsaved edits; a caller can ask for that read without waiting for the change event
- An unsaved edit of an earlier visit can be brought back together with the text it was made from, which then is its base
- After a write refused with 409 the edit stays, the refusing text is offered like a followed change and becomes the base, so a save queued after that replaces that text and nothing newer
- A test for whether an error is such a refusal

Invariants:
- Reads, reloads included, and saves of one file run one at a time in a single chain, so a slow old write never lands after a newer one and an own write's echo is recognised by its text
- A failure of the first load leaves the value null, except a 404 the caller allows to start blank, so no blank document overwrites a stored file
- A value read from the store replaces the shown one only while there is no unsaved edit, checked after the read; that covers followed changes and the read-back after a save
- While a load error is set and before the first read every save rejects and writes nothing
- Each path has its own session: an unsaved edit stays with its file and is back when its path is, and answers for a left file do not reach the shown one
- The base handed to a write is the text the shown value was made from: a change followed during an unsaved edit must not move it, or the save would drop that change
- A caller that saves by itself must, after a refusal, merge the refusing text first or wait for the user

State:
- One session per path shown so far, held in component state, keeps the edit, the last saved value, the last stored text, the load error, the bases of queued saves and the queue
- The edit is in the session object, not in React state, so a change arriving before the next render still sees it

Facts:
- The hook loads by itself when the shown path changes; with `followsRename` a new path is the same document and is not read again
- The codec must be a module constant, as every callback depends on it
- An edit is unsaved while it is not the identical value last saved, so an equal but newly created value counts as an edit; going back to the old text during a save counts too, once that save lands
- A followed read that finds a disk file missing is ignored, as the file is reported again once it is there; other failed reads set the load error unless there is an unsaved edit
- A failed read keeps the last stored text: without it the next save would have no base and the backend would overwrite whatever the file holds
- A followed text the codec refuses sets the load error, except for editors that merge changes themselves
- The save that Neovim triggers is made over the base Neovim names, returns the text as stored, since a store may merge or normalize it, and shows it unless an edit was made meanwhile
- When a store answers other text while the user typed on, the shown text stays and its base is the text that was sent, so the next save merges again
- `persist` takes the base when the save is queued, as the caller's text was made from that, and moves it only when an earlier save of this hook writes over that same text, else a save queued behind a running one is refused as a foreign change
- A followed or refusing text does not move a queued `persist` base; `persistFrom` takes the base when the save runs, as it produces the text then
- After a save the store merged, text typed meanwhile keeps the sent text as its base, not the merged one, else the merged-in lines would be overwritten
- A read or save of a left file still finishes in its own session, so a callback of the caller has to be checked against the session shown now, as `onFollowed` is

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useFollowFiles.ts`](useFollowFiles.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/useMarkdownDocument.ts`](../features/editor/useMarkdownDocument.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](../features/mobile/files/SourceEditor.tsx.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](../features/notebook/useNotebookFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRootFileDocument`](#interface-useRootFileDocument) | function | ×6 | ×6 | Load, edit and save one file the backend serves, and follow the changes others make to it. | `src/frontend/hooks/useRootFileDocument.ts:140-297` |
| [`FileLoadFailure`](#interface-FileLoadFailure) | type | ×5 | ×6 |  | `src/frontend/hooks/useRootFileDocument.ts:9` |
| [`TEXT_CODEC`](#interface-TEXT_CODEC) | constant | ×4 | ×4 |  | `src/frontend/hooks/useRootFileDocument.ts:17` |
| [`isRefusedOverStored`](#interface-isRefusedOverStored) | function | ×3 | ×3 | Whether a write failed because the store holds text it cannot merge with the written one. | `src/frontend/hooks/useRootFileDocument.ts:40-42` |
| [`DocumentCodec`](#interface-DocumentCodec) | interface | ×2 | ×2 | Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it. | `src/frontend/hooks/useRootFileDocument.ts:12-15` |
| [`loadFailureOf`](#interface-loadFailureOf) | function | ×2 | ×2 | Why a failed read of a file could not load it. | `src/frontend/hooks/useRootFileDocument.ts:45-51` |

<a id="interface-useRootFileDocument"></a>

**`useRootFileDocument`** · `src/frontend/hooks/useRootFileDocument.ts:140-297` · function · ×6 files · ×6 uses

```ts
export function useRootFileDocument<T>({ path, codec, write, blankWhenMissing, followsRename = false, readBackAfterSave = false, onFollowed, onReplaced }: RootFileDocumentOptions<T>)
```

Load, edit and save one file the backend serves, and follow the changes others make to it.

- `value` is null until the file was read. An unsaved edit is never replaced by a read
- While `loadError` is set, and before the first read, every save rejects and writes nothing. `reload` and the next change of the file try again
- Another `path` loads that file. An unsaved edit stays with its own file and is back when its path is

<a id="interface-FileLoadFailure"></a>

**`FileLoadFailure`** · `src/frontend/hooks/useRootFileDocument.ts:9` · type · ×5 files · ×6 uses

```ts
export type FileLoadFailure
```

<a id="interface-TEXT_CODEC"></a>

**`TEXT_CODEC`** · `src/frontend/hooks/useRootFileDocument.ts:17` · constant · ×4 files · ×4 uses

```ts
export const TEXT_CODEC: DocumentCodec<string>
```

<a id="interface-isRefusedOverStored"></a>

**`isRefusedOverStored`** · `src/frontend/hooks/useRootFileDocument.ts:40-42` · function · ×3 files · ×3 uses

```ts
export function isRefusedOverStored(error: unknown): boolean
```

Whether a write failed because the store holds text it cannot merge with the written one.

<a id="interface-DocumentCodec"></a>

**`DocumentCodec`** · `src/frontend/hooks/useRootFileDocument.ts:12-15` · interface · ×2 files · ×2 uses

```ts
export interface DocumentCodec<T>
```

Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it.

<a id="interface-loadFailureOf"></a>

**`loadFailureOf`** · `src/frontend/hooks/useRootFileDocument.ts:45-51` · function · ×2 files · ×2 uses

```ts
export function loadFailureOf(error: unknown): FileLoadFailure
```

Why a failed read of a file could not load it.
