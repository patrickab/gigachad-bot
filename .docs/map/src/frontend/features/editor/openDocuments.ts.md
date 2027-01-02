# `src/frontend/features/editor/openDocuments.ts`

Lets code that closes, replaces or moves a document first have its open editors save their unsaved text.

An editor ends when its document leaves its tab or window, and the next one reads the stored text. Each open editor registers a save here, and whatever is about to end or move the editor runs it first.

Consumes:
- A save function from each open editor, which answers false and tells the user why when it could not store
- The documents, tabs and canvas windows that enclose an editor, as marked in the React tree
- The Neovim setting
- Which paths a project rename moves

Provides:
- Saving a path runs the open editors of it and of everything shown inside it, and answers false when one failed; the document then has to stay where it is
- A leave-once-saved call for views: it skips the leave when a save is refused, or the view meanwhile shows another document, is gone or was asked to leave again
- Without an open editor nothing is awaited, so a leave or rename starts at once
- Saving the open documents of one project before it is renamed
- Whether an editor runs in Neovim, which follows a changed setting only once its text is saved

Invariants:
- A save is run before a document is taken out of its tab or window or moved, because the next editor reads the stored text
- An editor that holds unsaved text has to register: a path without a registered save counts as saved

State:
- A module-wide set of open editors, each with its save and the paths of its document and everything around it

Facts:
- Inclusion follows the React tree, not the screen: a snapped view's content lies outside every tab, so saving a tab's id does not reach its editors
- Editors register in a layout effect, so that they are there when the Neovim switch, a passive effect, looks for them
- A refused save keeps the editor in its former mode until the setting changes again or the document is opened anew

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/CanvasLedge.tsx`](../../app/_components/CanvasLedge.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/preview/NeovimAttachment.tsx`](../conversation/preview/NeovimAttachment.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)
- [`src/frontend/features/editor/MarkdownEditor.tsx`](MarkdownEditor.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/useCanvasHistory.ts`](canvas/useCanvasHistory.ts.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](diff/useDiffNeovim.ts.md)
- [`src/frontend/features/editor/snapViews.tsx`](snapViews.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](../pi/useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLeaveOnceSaved`](#interface-useLeaveOnceSaved) | function | ×11 | ×13 | A function that runs `leave`, which ends the editors of the document at `path`, once they are saved, and answers its… | `src/frontend/features/editor/openDocuments.ts:67-86` |
| [`useSavesOnMove`](#interface-useSavesOnMove) | function | ×7 | ×7 | Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored and tells the user why. | `src/frontend/features/editor/openDocuments.ts:24-33` |
| [`EnclosingDocument`](#interface-EnclosingDocument) | function | ×6 | ×12 | Counts every editor in `children` as shown inside the document at `path`, which may also be the id of a tab or canvas… | `src/frontend/features/editor/openDocuments.ts:17-21` |
| [`useNeovimInEditor`](#interface-useNeovimInEditor) | function | ×4 | ×4 | Whether the editor of `path` runs in Neovim. It follows a changed setting, whoever changed it, once `useSavesOnMove`… | `src/frontend/features/editor/openDocuments.ts:92-103` |
| [`saveOpenDocument`](#interface-saveOpenDocument) | function | ×3 | ×3 | Save what the open editors of `path` and those inside it hold unsaved. False when one could not: the document then has… | `src/frontend/features/editor/openDocuments.ts:52-54` |
| [`saveIfOpen`](#interface-saveIfOpen) | function | ×2 | ×2 | `saveOpenDocument`, but null without an open editor, so that leaving can start at once. | `src/frontend/features/editor/openDocuments.ts:42-44` |
| [`saveIfAnyOpen`](#interface-saveIfAnyOpen) | function | ×1 | ×1 | `saveIfOpen` of several documents. | `src/frontend/features/editor/openDocuments.ts:47-49` |
| [`saveProjectDocuments`](#interface-saveProjectDocuments) | function | ×1 | ×1 | `saveOpenDocument` of every document a rename of project `slug` moves. Null without an open one, so the rename can… | `src/frontend/features/editor/openDocuments.ts:57-59` |

<a id="interface-useLeaveOnceSaved"></a>

**`useLeaveOnceSaved`** · `src/frontend/features/editor/openDocuments.ts:67-86` · function · ×11 files · ×13 uses

```ts
export function useLeaveOnceSaved(path: string | undefined)
```

A function that runs `leave`, which ends the editors of the document at `path`, once they are saved, and answers its result.

- Without an open editor `leave` runs at once
- It does not run, and the answer is null, when a save is refused, whose editor shows why, or when meanwhile the view went on to another document, went away or was asked to leave again

<a id="interface-useSavesOnMove"></a>

**`useSavesOnMove`** · `src/frontend/features/editor/openDocuments.ts:24-33` · function · ×7 files · ×7 uses

```ts
export function useSavesOnMove(path: string, save: () => Promise<boolean>)
```

Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored and tells the user why.

<a id="interface-EnclosingDocument"></a>

**`EnclosingDocument`** · `src/frontend/features/editor/openDocuments.ts:17-21` · function · ×6 files · ×12 uses

```ts
export function EnclosingDocument({ path, children }: { path: string; children: ReactNode })
```

Counts every editor in `children` as shown inside the document at `path`, which may also be the id of a tab or canvas window.

<a id="interface-useNeovimInEditor"></a>

**`useNeovimInEditor`** · `src/frontend/features/editor/openDocuments.ts:92-103` · function · ×4 files · ×4 uses

```ts
export function useNeovimInEditor(path: string): boolean
```

Whether the editor of `path` runs in Neovim. It follows a changed setting, whoever changed it, once `useSavesOnMove` stored the text.
A refused save keeps the editor as it is until the setting changes again or the document is opened anew.

<a id="interface-saveOpenDocument"></a>

**`saveOpenDocument`** · `src/frontend/features/editor/openDocuments.ts:52-54` · function · ×3 files · ×3 uses

```ts
export async function saveOpenDocument(path: string): Promise<boolean>
```

Save what the open editors of `path` and those inside it hold unsaved. False when one could not: the document then has to stay where it is.

<a id="interface-saveIfOpen"></a>

**`saveIfOpen`** · `src/frontend/features/editor/openDocuments.ts:42-44` · function · ×2 files · ×2 uses

```ts
export function saveIfOpen(path: string): Promise<boolean> | null
```

`saveOpenDocument`, but null without an open editor, so that leaving can start at once.

<a id="interface-saveIfAnyOpen"></a>

**`saveIfAnyOpen`** · `src/frontend/features/editor/openDocuments.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function saveIfAnyOpen(paths: readonly string[]): Promise<boolean> | null
```

`saveIfOpen` of several documents.

<a id="interface-saveProjectDocuments"></a>

**`saveProjectDocuments`** · `src/frontend/features/editor/openDocuments.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function saveProjectDocuments(slug: string): Promise<boolean> | null
```

`saveOpenDocument` of every document a rename of project `slug` moves. Null without an open one, so the rename can start at once.
