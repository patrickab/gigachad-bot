# `src/frontend/lib/paths.ts`

Path helpers for the whole frontend: split, shorten, compare and classify file paths.

Files reach the frontend in two forms: absolute paths on the backend's disk and relative keys of documents the backend stores. These helpers tell them apart, decide how a file is shown, make paths readable and adapt the app's own addresses and browser storage keys to a factory preview.

Consumes:
- The base path and preview id of factory previews (`NEXT_PUBLIC_BASE_PATH`, `NEXT_PUBLIC_PREVIEW_ID` in `factory.yaml`)

Provides:
- The rule that a leading slash means a disk path and anything else a stored key
- How a file is shown, by extension: image, PDF, markdown or text
- Containment checks that respect folder boundaries, and relative paths between folders
- The natural sort order for file names
- `sessionStorage` keys kept apart per preview

Facts:
- A preview's id is its data folder, so it stays the same on a fresh database copy: tabs of chats made in the dropped copy are still restored
- Next prefixes its own links with the base path but not public files or URLs opened by hand; those need the helper here
- Only absolute notebook paths open in the notebook editor, since kernels and saves need the host path
- Dotfiles count as having no extension
- Paths are compared as text: dot segments and symlinks are not resolved

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/layout.tsx`](../app/layout.tsx.md)
- [`src/frontend/app/m/file/page.tsx`](../app/m/file/page.tsx.md)
- [`src/frontend/app/m/layout.tsx`](../app/m/layout.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/content/pdf/PdfLoadFailure.tsx`](../components/content/pdf/PdfLoadFailure.tsx.md)
- [`src/frontend/components/content/pdf/pdfjsWorker.ts`](../components/content/pdf/pdfjsWorker.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/features/chat/messages/SandboxOutputElement.tsx`](../features/chat/messages/SandboxOutputElement.tsx.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](../features/editor/DocumentEditor.tsx.md)
- [`src/frontend/features/editor/DocumentPicker.tsx`](../features/editor/DocumentPicker.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](../features/editor/canvas/attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](../features/editor/canvas/attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](../features/editor/diff/useDiffNeovim.ts.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../features/editor/snapViews.tsx.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx`](../features/factory/panel/setup/FactorySetupDialog.tsx.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/latex/LatexRootPicker.tsx`](../features/latex/LatexRootPicker.tsx.md)
- [`src/frontend/features/latex/present/presentParams.ts`](../features/latex/present/presentParams.ts.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](../features/mobile/files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/files/FileReader.tsx`](../features/mobile/files/FileReader.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../features/mobile/review/DiffView.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](../features/mobile/sessions/sessionEntries.ts.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](../features/mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](../features/navigation/ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../features/navigation/itemKinds.ts.md)
- [`src/frontend/features/navigation/tabs.ts`](../features/navigation/tabs.ts.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](../features/navigation/useDeleteChat.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../features/notebook/NotebookEditor.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../features/threads/sessionCheckouts.ts.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../features/workbench/InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../features/workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../features/workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../features/workbench/Workbench.tsx.md)
- [`src/frontend/features/workbench/quote.ts`](../features/workbench/quote.ts.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../hooks/useFollowFiles.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/api/references.ts`](client/api/references.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](domain/fileContent.ts.md)
- [`src/frontend/lib/domain/files.ts`](domain/files.ts.md)
- [`src/frontend/lib/domain/latex.ts`](domain/latex.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](domain/workbench.ts.md)
- [`src/frontend/lib/fuzzy.ts`](fuzzy.ts.md)
- [`src/frontend/lib/pathTree.ts`](pathTree.ts.md)
- [`src/frontend/lib/perf/smoothness.ts`](perf/smoothness.ts.md)
- [`src/frontend/lib/perf/view.ts`](perf/view.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](workbenchLead.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`baseName`](#interface-baseName) | function | ×52 | ×81 | Return the last segment of a slash-separated path. | `src/frontend/lib/paths.ts:2-5` |
| [`isInside`](#interface-isInside) | function | ×17 | ×28 | Whether `path` is `root` or below it, `/a/foobar` is not inside `/a/foo`. | `src/frontend/lib/paths.ts:85-88` |
| [`dirName`](#interface-dirName) | function | ×14 | ×21 | Return everything before the last slash, or "" when there is none. | `src/frontend/lib/paths.ts:8-11` |
| [`kindOf`](#interface-kindOf) | function | ×13 | ×17 | How a file is shown: image and PDF from the raw URL, markdown rendered, anything else as text. | `src/frontend/lib/paths.ts:60-66` |
| [`shortPath`](#interface-shortPath) | function | ×11 | ×19 | `path` with a home directory shown as `~`. | `src/frontend/lib/paths.ts:14-16` |
| [`relativeIn`](#interface-relativeIn) | function | ×9 | ×13 | `path` relative to the directory `base` when below it, else unchanged. | `src/frontend/lib/paths.ts:91-94` |
| [`isDiskPath`](#interface-isDiskPath) | constant | ×8 | ×12 | Disk paths are absolute, a stored key like `project/notes.md` is not and gets its change events from the sync feed. | `src/frontend/lib/paths.ts:74` |
| [`appPath`](#interface-appPath) | function | ×7 | ×10 | `path` (with its leading slash) of this app under the base path it is served at. | `src/frontend/lib/paths.ts:31-33` |
| [`extOf`](#interface-extOf) | function | ×7 | ×7 | Lowercase extension of the file name without the dot, "" for none (dotfiles like ".env" have none). | `src/frontend/lib/paths.ts:53-57` |
| [`PATH_COLLATOR`](#interface-PATH_COLLATOR) | constant | ×6 | ×7 | Natural, case-insensitive order for paths and file names ("file2" before "file10"). | `src/frontend/lib/paths.ts:77` |
| [`trimSlash`](#interface-trimSlash) | function | ×5 | ×14 | `path` without trailing slashes, the root `/` stays. | `src/frontend/lib/paths.ts:80-82` |
| [`abbreviatePath`](#interface-abbreviatePath) | function | ×2 | ×4 | `path` cut to `&lt;root>&lt;first dir>/.../&lt;last dir>`, e.g. `~/git/.../feat`; paths with fewer than three dirs stay whole. | `src/frontend/lib/paths.ts:19-23` |
| [`isNotebookPath`](#interface-isNotebookPath) | function | ×2 | ×2 | Whether `path` is a notebook the notebook editor opens: an absolute `.ipynb` (kernels and saves need the host path). | `src/frontend/lib/paths.ts:69-71` |
| [`sessionKey`](#interface-sessionKey) | function | ×2 | ×2 | The `sessionStorage` key of `name` for this app's data. | `src/frontend/lib/paths.ts:43-46` |
| [`FileKind`](#interface-FileKind) | type | ×1 | ×1 |  | `src/frontend/lib/paths.ts:50` |
| [`relativeTo`](#interface-relativeTo) | function | ×1 | ×1 | `path` relative to the directory `folder`: `chapters/intro.tex`, or `../main.tex` when it lies above or beside the… | `src/frontend/lib/paths.ts:97-104` |

<a id="interface-baseName"></a>

**`baseName`** · `src/frontend/lib/paths.ts:2-5` · function · ×52 files · ×81 uses

```ts
export function baseName(path: string): string
```

Return the last segment of a slash-separated path.

<a id="interface-isInside"></a>

**`isInside`** · `src/frontend/lib/paths.ts:85-88` · function · ×17 files · ×28 uses

```ts
export function isInside(path: string, root: string): boolean
```

Whether `path` is `root` or below it, `/a/foobar` is not inside `/a/foo`.

<a id="interface-dirName"></a>

**`dirName`** · `src/frontend/lib/paths.ts:8-11` · function · ×14 files · ×21 uses

```ts
export function dirName(path: string): string
```

Return everything before the last slash, or "" when there is none.

<a id="interface-kindOf"></a>

**`kindOf`** · `src/frontend/lib/paths.ts:60-66` · function · ×13 files · ×17 uses

```ts
export function kindOf(path: string): FileKind
```

How a file is shown: image and PDF from the raw URL, markdown rendered, anything else as text.

<a id="interface-shortPath"></a>

**`shortPath`** · `src/frontend/lib/paths.ts:14-16` · function · ×11 files · ×19 uses

```ts
export function shortPath(path: string): string
```

`path` with a home directory shown as `~`.

<a id="interface-relativeIn"></a>

**`relativeIn`** · `src/frontend/lib/paths.ts:91-94` · function · ×9 files · ×13 uses

```ts
export function relativeIn(base: string, path: string): string
```

`path` relative to the directory `base` when below it, else unchanged.

<a id="interface-isDiskPath"></a>

**`isDiskPath`** · `src/frontend/lib/paths.ts:74` · constant · ×8 files · ×12 uses

```ts
export const isDiskPath
```

Disk paths are absolute, a stored key like `project/notes.md` is not and gets its change events from the sync feed.

<a id="interface-appPath"></a>

**`appPath`** · `src/frontend/lib/paths.ts:31-33` · function · ×7 files · ×10 uses

```ts
export function appPath(path: string): string
```

`path` (with its leading slash) of this app under the base path it is served at.

- A factory preview sits under `NEXT_PUBLIC_BASE_PATH` behind the preview gate, next.config.mjs reads the same variable
- Next prefixes its own links and bundles, not `public/` files or URLs opened by hand

<a id="interface-extOf"></a>

**`extOf`** · `src/frontend/lib/paths.ts:53-57` · function · ×7 files · ×7 uses

```ts
export function extOf(path: string): string
```

Lowercase extension of the file name without the dot, "" for none (dotfiles like ".env" have none).

<a id="interface-PATH_COLLATOR"></a>

**`PATH_COLLATOR`** · `src/frontend/lib/paths.ts:77` · constant · ×6 files · ×7 uses

```ts
export const PATH_COLLATOR
```

Natural, case-insensitive order for paths and file names ("file2" before "file10").

<a id="interface-trimSlash"></a>

**`trimSlash`** · `src/frontend/lib/paths.ts:80-82` · function · ×5 files · ×14 uses

```ts
export function trimSlash(path: string): string
```

`path` without trailing slashes, the root `/` stays.

<a id="interface-abbreviatePath"></a>

**`abbreviatePath`** · `src/frontend/lib/paths.ts:19-23` · function · ×2 files · ×4 uses

```ts
export function abbreviatePath(path: string): string
```

`path` cut to `<root><first dir>/.../<last dir>`, e.g. `~/git/.../feat`; paths with fewer than three dirs stay whole.

<a id="interface-isNotebookPath"></a>

**`isNotebookPath`** · `src/frontend/lib/paths.ts:69-71` · function · ×2 files · ×2 uses

```ts
export function isNotebookPath(path: string): boolean
```

Whether `path` is a notebook the notebook editor opens: an absolute `.ipynb` (kernels and saves need the host path).

<a id="interface-sessionKey"></a>

**`sessionKey`** · `src/frontend/lib/paths.ts:43-46` · function · ×2 files · ×2 uses

```ts
export function sessionKey(name: string): string
```

The `sessionStorage` key of `name` for this app's data.

- All previews share the preview gate's origin and reuse each other's ports, but each has a database of its own: without the
  preview's id in the key one would restore the tabs of another, whose chats it does not have
- The id stays the same when a preview starts again on a fresh database copy: tabs of chats made in the dropped copy are
  still restored then

<a id="interface-FileKind"></a>

**`FileKind`** · `src/frontend/lib/paths.ts:50` · type · ×1 files · ×1 uses

```ts
export type FileKind
```

<a id="interface-relativeTo"></a>

**`relativeTo`** · `src/frontend/lib/paths.ts:97-104` · function · ×1 files · ×1 uses

```ts
export function relativeTo(folder: string, path: string): string
```

`path` relative to the directory `folder`: `chapters/intro.tex`, or `../main.tex` when it lies above or beside the folder.
