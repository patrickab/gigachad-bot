# `src/frontend/lib/paths.ts`

Path helpers for the whole frontend: split, shorten, compare and classify file paths.

Files reach the frontend in two forms: absolute paths on the backend's disk and relative keys of documents the backend stores. These helpers tell them apart, decide what kind of file a path is, make paths readable and adapt the app's own addresses to a factory preview.

Consumes:
- The base path of factory previews (`NEXT_PUBLIC_BASE_PATH` in `factory.yaml`)
- The rule for which stored paths are architecture sources

Provides:
- The rule that a leading slash means a disk path and anything else a stored key
- The one rule for a path's kind, by which views that open files choose: image, PDF, markdown, canvas, plot, notebook, architecture or text
- Containment checks that respect folder boundaries, and relative paths between folders
- The natural sort order for file names

Facts:
- Next prefixes its own links with the base path but not public files or URLs opened by hand; those need the helper here
- An `.ipynb` is a notebook only on disk, since kernels and saves need the host path; a stored one is text
- A `.c4` file is `architecture` only as a stored source of a project's diagram; on disk it is text
- Only `.plot.json` is a plot by its path; what a text holds is judged by `lib/domain/fileContent.ts`
- Dotfiles count as having no extension
- Paths are compared as text: dot segments and symlinks are not resolved

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/domain/architecturePaths.ts`](domain/architecturePaths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/layout.tsx`](../app/layout.tsx.md)
- [`src/frontend/app/m/file/page.tsx`](../app/m/file/page.tsx.md)
- [`src/frontend/app/m/layout.tsx`](../app/m/layout.tsx.md)
- [`src/frontend/components/content/LazyPdfViewer.tsx`](../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/content/pdf/PdfLoadFailure.tsx`](../components/content/pdf/PdfLoadFailure.tsx.md)
- [`src/frontend/components/content/pdf/pdfjsWorker.ts`](../components/content/pdf/pdfjsWorker.ts.md)
- [`src/frontend/components/ui/ReplacedTexts.tsx`](../components/ui/ReplacedTexts.tsx.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/features/chat/attachToComposer.ts`](../features/chat/attachToComposer.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](../features/editor/DocumentEditor.tsx.md)
- [`src/frontend/features/editor/DocumentPicker.tsx`](../features/editor/DocumentPicker.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/MarkdownEditor.tsx`](../features/editor/MarkdownEditor.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](../features/editor/canvas/attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](../features/editor/canvas/attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](../features/editor/diff/useDiffNeovim.ts.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../features/editor/snapViews.tsx.md)
- [`src/frontend/features/editor/useEditorView.ts`](../features/editor/useEditorView.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../features/factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../features/factory/panel/brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/mapAgentView.ts`](../features/factory/panel/mapAgentView.ts.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx`](../features/factory/panel/setup/FactorySetupDialog.tsx.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../features/factory/useFactoryRepos.ts.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/latex/LatexRootPicker.tsx`](../features/latex/LatexRootPicker.tsx.md)
- [`src/frontend/features/latex/present/presentParams.ts`](../features/latex/present/presentParams.ts.md)
- [`src/frontend/features/mobile/PhoneOffer.tsx`](../features/mobile/PhoneOffer.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](../features/mobile/files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/files/FileReader.tsx`](../features/mobile/files/FileReader.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../features/mobile/review/DiffView.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../features/mobile/routes.ts.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](../features/mobile/sessions/sessionEntries.ts.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](../features/mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](../features/navigation/ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../features/navigation/itemKinds.ts.md)
- [`src/frontend/features/navigation/tabs.ts`](../features/navigation/tabs.ts.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](../features/navigation/useDeleteChat.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../features/notebook/NotebookEditor.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/OtherSessions.tsx`](../features/pi/OtherSessions.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../features/pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](../features/pi/repo-map/snapRepoMapView.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/threads/ThreadAgents.tsx`](../features/threads/ThreadAgents.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../features/threads/sessionCheckouts.ts.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../features/workbench/InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../features/workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../features/workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../features/workbench/Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../features/workbench/WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/quote.ts`](../features/workbench/quote.ts.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../hooks/useFollowFiles.ts.md)
- [`src/frontend/hooks/usePreviewModels.ts`](../hooks/usePreviewModels.ts.md)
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
- [`src/frontend/lib/perf/requestHeaders.ts`](perf/requestHeaders.ts.md)
- [`src/frontend/lib/perf/smoothness.ts`](perf/smoothness.ts.md)
- [`src/frontend/lib/perf/view.ts`](perf/view.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](workbenchLead.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`baseName`](#interface-baseName) | function | ×58 | ×94 |  | `src/frontend/lib/paths.ts:4-7` |
| [`isInside`](#interface-isInside) | function | ×18 | ×28 | Whether `path` is `root` or below it. | `src/frontend/lib/paths.ts:79-82` |
| [`dirName`](#interface-dirName) | function | ×16 | ×23 | Everything before the last slash, "" when there is none. | `src/frontend/lib/paths.ts:10-13` |
| [`kindOf`](#interface-kindOf) | function | ×16 | ×27 | The one rule for what kind of file `path` is, by which every view that opens files chooses. What a text holds:… | `src/frontend/lib/paths.ts:55-65` |
| [`shortPath`](#interface-shortPath) | function | ×11 | ×19 |  | `src/frontend/lib/paths.ts:15-17` |
| [`relativeIn`](#interface-relativeIn) | function | ×10 | ×14 | Unchanged when `path` is not below `base`. | `src/frontend/lib/paths.ts:85-88` |
| [`appPath`](#interface-appPath) | function | ×9 | ×13 | `path` under the base path the app is served at, for `public/` files and hand-opened URLs, which Next does not prefix. | `src/frontend/lib/paths.ts:30-32` |
| [`isDiskPath`](#interface-isDiskPath) | constant | ×9 | ×12 | A relative path like `project/notes.md` is a stored key, not a file on disk. | `src/frontend/lib/paths.ts:68` |
| [`extOf`](#interface-extOf) | function | ×7 | ×7 | Lowercase extension without the dot, "" for none, also for dotfiles like `.env`. | `src/frontend/lib/paths.ts:42-46` |
| [`trimSlash`](#interface-trimSlash) | function | ×7 | ×14 | Drops trailing slashes, the root `/` stays. | `src/frontend/lib/paths.ts:74-76` |
| [`PATH_COLLATOR`](#interface-PATH_COLLATOR) | constant | ×6 | ×7 | Natural, case-insensitive order: "file2" before "file10". | `src/frontend/lib/paths.ts:71` |
| [`PDF_WORKER_URL`](#interface-PDF_WORKER_URL) | constant | ×2 | ×2 | pdf.js's worker, which next.config.mjs copies into public/. | `src/frontend/lib/paths.ts:35` |
| [`abbreviatePath`](#interface-abbreviatePath) | function | ×2 | ×4 | E.g. `~/git/.../feat`; paths with fewer than three directories stay whole. | `src/frontend/lib/paths.ts:20-24` |
| [`isPreview`](#interface-isPreview) | constant | ×2 | ×2 | Only a factory preview is served under a base path. | `src/frontend/lib/paths.ts:27` |
| [`FileKind`](#interface-FileKind) | type | ×1 | ×1 |  | `src/frontend/lib/paths.ts:39` |
| [`relativeTo`](#interface-relativeTo) | function | ×1 | ×1 | Unlike `relativeIn`, climbs with `..` to a path above or beside `folder`. | `src/frontend/lib/paths.ts:91-98` |

<a id="interface-baseName"></a>

**`baseName`** · `src/frontend/lib/paths.ts:4-7` · function · ×58 files · ×94 uses

```ts
export function baseName(path: string): string
```

<a id="interface-isInside"></a>

**`isInside`** · `src/frontend/lib/paths.ts:79-82` · function · ×18 files · ×28 uses

```ts
export function isInside(path: string, root: string): boolean
```

Whether `path` is `root` or below it.

<a id="interface-dirName"></a>

**`dirName`** · `src/frontend/lib/paths.ts:10-13` · function · ×16 files · ×23 uses

```ts
export function dirName(path: string): string
```

Everything before the last slash, "" when there is none.

<a id="interface-kindOf"></a>

**`kindOf`** · `src/frontend/lib/paths.ts:55-65` · function · ×16 files · ×27 uses

```ts
export function kindOf(path: string): FileKind
```

The one rule for what kind of file `path` is, by which every view that opens files chooses. What a text holds: `fileContentOf`.

- `notebook`: on disk only, as kernels and saves need the host path; a stored `.ipynb` is text
- `architecture`: a stored `.c4` source of a project's diagram; on disk it is text
- `plot`: the plot tool's `.plot.json`; any other `.json` is text

<a id="interface-shortPath"></a>

**`shortPath`** · `src/frontend/lib/paths.ts:15-17` · function · ×11 files · ×19 uses

```ts
export function shortPath(path: string): string
```

<a id="interface-relativeIn"></a>

**`relativeIn`** · `src/frontend/lib/paths.ts:85-88` · function · ×10 files · ×14 uses

```ts
export function relativeIn(base: string, path: string): string
```

Unchanged when `path` is not below `base`.

<a id="interface-appPath"></a>

**`appPath`** · `src/frontend/lib/paths.ts:30-32` · function · ×9 files · ×13 uses

```ts
export function appPath(path: string): string
```

`path` under the base path the app is served at, for `public/` files and hand-opened URLs, which Next does not prefix.

<a id="interface-isDiskPath"></a>

**`isDiskPath`** · `src/frontend/lib/paths.ts:68` · constant · ×9 files · ×12 uses

```ts
export const isDiskPath
```

A relative path like `project/notes.md` is a stored key, not a file on disk.

<a id="interface-extOf"></a>

**`extOf`** · `src/frontend/lib/paths.ts:42-46` · function · ×7 files · ×7 uses

```ts
export function extOf(path: string): string
```

Lowercase extension without the dot, "" for none, also for dotfiles like `.env`.

<a id="interface-trimSlash"></a>

**`trimSlash`** · `src/frontend/lib/paths.ts:74-76` · function · ×7 files · ×14 uses

```ts
export function trimSlash(path: string): string
```

Drops trailing slashes, the root `/` stays.

<a id="interface-PATH_COLLATOR"></a>

**`PATH_COLLATOR`** · `src/frontend/lib/paths.ts:71` · constant · ×6 files · ×7 uses

```ts
export const PATH_COLLATOR
```

Natural, case-insensitive order: "file2" before "file10".

<a id="interface-PDF_WORKER_URL"></a>

**`PDF_WORKER_URL`** · `src/frontend/lib/paths.ts:35` · constant · ×2 files · ×2 uses

```ts
export const PDF_WORKER_URL
```

pdf.js's worker, which next.config.mjs copies into public/.

<a id="interface-abbreviatePath"></a>

**`abbreviatePath`** · `src/frontend/lib/paths.ts:20-24` · function · ×2 files · ×4 uses

```ts
export function abbreviatePath(path: string): string
```

E.g. `~/git/.../feat`; paths with fewer than three directories stay whole.

<a id="interface-isPreview"></a>

**`isPreview`** · `src/frontend/lib/paths.ts:27` · constant · ×2 files · ×2 uses

```ts
export const isPreview
```

Only a factory preview is served under a base path.

<a id="interface-FileKind"></a>

**`FileKind`** · `src/frontend/lib/paths.ts:39` · type · ×1 files · ×1 uses

```ts
export type FileKind
```

<a id="interface-relativeTo"></a>

**`relativeTo`** · `src/frontend/lib/paths.ts:91-98` · function · ×1 files · ×1 uses

```ts
export function relativeTo(folder: string, path: string): string
```

Unlike `relativeIn`, climbs with `..` to a path above or beside `folder`.
