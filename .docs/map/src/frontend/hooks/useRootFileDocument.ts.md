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
- Saves and the reads of followed changes run one at a time in a single chain, so a slow old write never lands after a newer one and an own write's echo is recognised; the caller's own `reload` runs outside it
- A failure of the first load leaves the value null, except a 404 the caller allows to start blank, so no blank document overwrites a stored file
- A value read from the store replaces the shown one only while there is no unsaved edit, checked after the read; that covers followed changes and the read-back after a save
- A caller must not save while a load error is set: the value may be older than the file
- A caller that edits is mounted once per path: an unsaved edit would otherwise count for the next file
- The base handed to a write is the text the shown value was made from: a change followed during an unsaved edit must not move it, or the save would drop that change
- A caller that saves by itself must, after a refusal, merge the refusing text first or wait for the user

State:
- The shown value and load error live in component state; the last edit, the last saved value, the last stored text and the bases of queued `persist` calls live in refs
- The edit is in a ref, so a change arriving before the next render still sees it

Facts:
- The hook does not load by itself: the caller has to start the first load in an effect
- The codec must be a module constant, as every callback depends on it
- An edit is unsaved while it is not the identical value last saved, so an equal but newly created value counts as an edit; going back to the old text during a save counts too, once that save lands
- A failed read of a followed disk change is ignored, as a half-done write reports again; one of a stored document counts like a failed load unless there is an unsaved edit, because it is reported once
- A failed load forgets the last stored text, so the next followed change is applied even with the same text and clears the error
- A followed text the codec refuses sets the load error, except for editors that merge changes themselves
- The save that Neovim triggers is made over the base Neovim names, returns the text as stored, since a store may merge or normalize it, and shows it unless an edit was made meanwhile
- When a store answers other text while the user typed on, the shown text stays and its base is the text that was sent, so the next save merges again
- `persist` takes the base when the save is queued, as the caller's text was made from that, and moves it only when an earlier save of this hook writes over that same text, else a save queued behind a running one is refused as a foreign change
- A followed or refusing text does not move a queued `persist` base; `persistFrom` takes the base when the save runs, as it produces the text then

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
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](../features/mobile/files/SourceEditor.tsx.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](../features/notebook/useNotebookFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRootFileDocument`](#interface-useRootFileDocument) | function | ×5 | ×5 | Load, edit and save one file the backend serves, as `codec` reads its text. | `src/frontend/hooks/useRootFileDocument.ts:65-236` |
| [`FileLoadFailure`](#interface-FileLoadFailure) | type | ×4 | ×5 |  | `src/frontend/hooks/useRootFileDocument.ts:13` |
| [`TEXT_CODEC`](#interface-TEXT_CODEC) | constant | ×3 | ×3 | Plain text documents edit the stored text itself. | `src/frontend/hooks/useRootFileDocument.ts:22` |
| [`isRefusedOverStored`](#interface-isRefusedOverStored) | function | ×3 | ×3 | Whether a write failed because the store holds text it cannot merge with the written one. | `src/frontend/hooks/useRootFileDocument.ts:43-45` |
| [`DocumentCodec`](#interface-DocumentCodec) | interface | ×2 | ×2 | Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it. | `src/frontend/hooks/useRootFileDocument.ts:16-19` |
| [`loadFailureOf`](#interface-loadFailureOf) | function | ×1 | ×1 | Why a failed read of a file could not load it. | `src/frontend/hooks/useRootFileDocument.ts:48-54` |

<a id="interface-useRootFileDocument"></a>

**`useRootFileDocument`** · `src/frontend/hooks/useRootFileDocument.ts:65-236` · function · ×5 files · ×5 uses

```ts
export function useRootFileDocument<T>({ path, codec, write, blankWhenMissing, readBackAfterSave = false, onSaved, onFollowed }: RootFileDocumentOptions<T>)
```

Load, edit and save one file the backend serves, as `codec` reads its text.

- Saves are chained so an earlier slow write can never resolve after, and clobber, a newer one, and a followed change is read behind them, so the echo of an own write is recognised
- Follows the file (`useFollowFiles`): a change of `path` replaces the value unless it holds an unsaved edit
- The caller starts the first load, `reload()` in an effect. One that calls `setValue` is mounted once per path: an edit belongs to the file it was made in
- Any failure of the first load except a tolerated 404 leaves `value` null, so nothing can save a blank document over the stored file
- While `loadError` is set the caller must not save: `value` may be older than what the file holds now

<a id="interface-FileLoadFailure"></a>

**`FileLoadFailure`** · `src/frontend/hooks/useRootFileDocument.ts:13` · type · ×4 files · ×5 uses

```ts
export type FileLoadFailure
```

<a id="interface-TEXT_CODEC"></a>

**`TEXT_CODEC`** · `src/frontend/hooks/useRootFileDocument.ts:22` · constant · ×3 files · ×3 uses

```ts
export const TEXT_CODEC: DocumentCodec<string>
```

Plain text documents edit the stored text itself.

<a id="interface-isRefusedOverStored"></a>

**`isRefusedOverStored`** · `src/frontend/hooks/useRootFileDocument.ts:43-45` · function · ×3 files · ×3 uses

```ts
export function isRefusedOverStored(error: unknown): boolean
```

Whether a write failed because the store holds text it cannot merge with the written one.

<a id="interface-DocumentCodec"></a>

**`DocumentCodec`** · `src/frontend/hooks/useRootFileDocument.ts:16-19` · interface · ×2 files · ×2 uses

```ts
export interface DocumentCodec<T>
```

Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it.

<a id="interface-loadFailureOf"></a>

**`loadFailureOf`** · `src/frontend/hooks/useRootFileDocument.ts:48-54` · function · ×1 files · ×1 uses

```ts
export function loadFailureOf(error: unknown): FileLoadFailure
```

Why a failed read of a file could not load it.
