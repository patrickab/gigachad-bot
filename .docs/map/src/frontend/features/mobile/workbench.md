# `src/frontend/features/mobile/workbench`

Workbench documents on the phone: a list by project, and a page per document to read, edit its source and ask its agent.

The workbench is where the app's Markdown and LaTeX documents are worked on together with an agent. Its list on the phone also holds the LaTeX projects in a project's folder (the one linked to it, or else the mount named like it), and tabs lead from it to the list of canvases; a login without host access gets no tabs. Opening a listed document has the backend prepare it, and a stored document moves to disk with that, so the page's address takes its new path. The page then shows the Markdown or the built LaTeX PDF, or the source to edit as a second view. The chat opens as a panel below, so the document stays in sight while the agent changes it. It continues the thread the desktop's workbench chat would pick; the threads belong to the file for Markdown and to the project folder for LaTeX. No thread starts before the user first opens the panel. When files change on disk, Markdown is read again in place and LaTeX is rebuilt; a failed build keeps the newest PDF on screen with the errors above it.

## Boundaries

- The rule for which documents belong in the workbench, the preparing of a document and the link from a document to its thread are shared with the desktop, not defined here

## Where to change

- Change how the page follows LaTeX changes, shows build errors or switches between reading and source: `src/frontend/features/mobile/workbench/DocumentScreen.tsx`
- Change how the agent is told which document a message is about: `src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`DocumentChatSheet.tsx`](workbench/DocumentChatSheet.tsx.md) | The agent chat about a workbench document on the phone, as a panel under the document's view. |
| [`DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)       | The phone's page for one workbench document: Markdown or the built LaTeX PDF, its source to edit, and its agent chat. |
| [`WorkbenchList.tsx`](workbench/WorkbenchList.tsx.md)         | The phone's list of workbench documents, Markdown and LaTeX, grouped by project. |
| [`WorkbenchTabs.tsx`](workbench/WorkbenchTabs.tsx.md)         | Tabs that switch the phone between its list of documents and its list of canvases. |

## Entry points

- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md) — Phone page of a workbench document

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/files/`](files.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/features/workbench/`](../workbench.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/app/m/canvases/`](../../app/m/canvases.md)
- [`src/frontend/app/m/document/`](../../app/m/document.md)
- [`src/frontend/app/m/workbench/`](../../app/m/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkbenchTabs`](workbench/WorkbenchTabs.tsx.md#interface-WorkbenchTabs) | function | ×2 | ×2 |  | `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:14-26` |
| [`DocumentScreen`](workbench/DocumentScreen.tsx.md#interface-DocumentScreen) | function | ×1 | ×1 | `listedPath` is a stored key or a disk path. | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:47-125` |
| [`WorkbenchList`](workbench/WorkbenchList.tsx.md#interface-WorkbenchList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:52-75` |

**`WorkbenchTabs`** · `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:14-26` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchTabs({ current }: { current: string })
```

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:47-125` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

`listedPath` is a stored key or a disk path.

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:52-75` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```
