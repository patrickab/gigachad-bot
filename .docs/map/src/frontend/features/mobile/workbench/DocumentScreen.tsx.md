# `src/frontend/features/mobile/workbench/DocumentScreen.tsx`

The phone's page for one workbench document: Markdown or the built LaTeX PDF, its source to edit, and its agent chat.
Entry: Phone page of a workbench document

It prepares the document as the desktop workbench does. Changes made elsewhere, for instance by the agent in the chat, show up by themselves and leave the reader in place: the Markdown view follows its file and LaTeX is rebuilt.

Consumes:
- The preparation of a listed document through the hook shared with the desktop workbench (`usePreparedWorkbench`), which reports the new path of a document that moved to disk
- The LaTeX project of the file and the shared build hook, which rebuilds on changes in the project folder
- The file tree of the mounted folders, for the LaTeX source files of a project
- The phone's source editor, which saves the file and keeps unsaved edits

Provides:
- The same chat as on the desktop: per project folder for LaTeX, per file for Markdown
- For LaTeX, a pick among the source files of the project folder in the source view
- A document that preparing moved replaces the address with its new path, so that a reload still finds it

State:
- The shown view, the picked source file, whether the document moved, and whether the chat is open and was ever opened, in component state

Facts:
- The document page keys this screen by the listed path, so its state starts anew when the address takes a moved document's new path; once moved, the old screen shows only the loading placeholder
- A build with new content has a new PDF path, so the PDF view is identified by the project's root file; keyed by the PDF path it would restart at page one on every build
- The Markdown view must not be remounted on a file change: it follows the file itself, and a remount would send the reader to the top
- A failed build keeps showing the newest PDF on disk, with the build's errors above it
- A LaTeX project without a root file shows a notice; no root can be chosen here
- The source list asks for a tree with only the project folder listed completely, since listing every mounted file takes seconds; nested mounts list a file more than once, so paths are deduplicated
- For a listed LaTeX document the PDF viewer is preloaded before prepare and build, so the built PDF does not wait for its code

## Directory

- [`src/frontend/features/mobile/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](../files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/files/index.ts`](../files/index.ts.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/screenTrail.ts`](../screenTrail.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](DocumentChatSheet.tsx.md)
- [`src/frontend/features/workbench/usePreparedWorkbench.ts`](../../workbench/usePreparedWorkbench.ts.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../../../hooks/useLatexBuild.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../../lib/domain/latex.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/app/m/document/page.tsx`](../../../app/m/document/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentScreen`](#interface-DocumentScreen) | function | ×1 | ×1 | `listedPath` is a stored key or a disk path. | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:47-125` |

<a id="interface-DocumentScreen"></a>

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:47-125` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

`listedPath` is a stored key or a disk path.
