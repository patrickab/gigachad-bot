# `src/frontend/hooks/useLoaded.ts`

React hook that loads the value belonging to a key and never shows the value of an earlier key

Consumes:
- A load function with a stable identity

Provides:
- The value is undefined while loading, after a failure and for a null key; the failure is returned separately

Invariants:
- Every answer carries the key and load function it was read with, so a late one never passes for the current read

Facts:
- Loading and a null key look the same to the caller: both give no value and no error

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useLoadWhile.ts`](useLoadWhile.ts.md)

## Imported by

- [`src/frontend/components/content/WholeOutput.tsx`](../components/content/WholeOutput.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](../features/chat/ChatPreview.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/chat/useChatSkills.ts`](../features/chat/useChatSkills.ts.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/factory/ChangelogView.tsx`](../features/factory/ChangelogView.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../features/factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](../features/factory/panel/WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](../features/factory/panel/setup/FactorySetupForm.tsx.md)
- [`src/frontend/features/latex/present/PresenterView.tsx`](../features/latex/present/PresenterView.tsx.md)
- [`src/frontend/features/latex/present/slideEmbeds.ts`](../features/latex/present/slideEmbeds.ts.md)
- [`src/frontend/features/latex/useLatexTemplates.ts`](../features/latex/useLatexTemplates.ts.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../features/mobile/files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadPlot.tsx`](../features/pi/ThreadPlot.tsx.md)
- [`src/frontend/features/pi/WorktreeNote.tsx`](../features/pi/WorktreeNote.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../features/pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoNodePage.tsx`](../features/pi/repo-map/RepoNodePage.tsx.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](../features/pi/useSkillCommands.ts.md)
- [`src/frontend/features/sharing/useSharedResource.ts`](../features/sharing/useSharedResource.ts.md)
- [`src/frontend/features/store/piPackages.tsx`](../features/store/piPackages.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../features/threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadBranches.ts`](../features/threads/useThreadBranches.ts.md)
- [`src/frontend/features/threads/useThreadCommands.ts`](../features/threads/useThreadCommands.ts.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../features/workbench/FileChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLoaded`](#interface-useLoaded) | function | ×34 | ×38 | What `load(key)` resolves to, read again when `key` or `load` changes. `load` must be stable. | `src/frontend/hooks/useLoaded.ts:25-37` |

<a id="interface-useLoaded"></a>

**`useLoaded`** · `src/frontend/hooks/useLoaded.ts:25-37` · function · ×34 files · ×38 uses

```ts
export function useLoaded<K, T>(key: K | null, load: (key: K) => Promise<T>): LoadedValue<T>
```

What `load(key)` resolves to, read again when `key` or `load` changes. `load` must be stable.
