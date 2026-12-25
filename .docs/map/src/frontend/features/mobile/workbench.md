# `src/frontend/features/mobile/workbench`

Workbench documents on the phone: a list by project, and a read-only page per document with its agent chat.

The workbench is where the app's Markdown and LaTeX documents are worked on together with an agent. The phone offers no editor: the user reads the document and asks the agent in the chat for changes. Opening a listed document has the backend prepare it, which yields its path on disk; the page then shows the Markdown or the built LaTeX PDF. The chat continues the agent thread last opened for the document, on the desktop or the phone, or a new one when there is none; the threads, of which there can be several, belong to the file for Markdown and to the project folder for LaTeX. It is opened only when the user first opens the sheet. When files change on disk, Markdown is read again and LaTeX is rebuilt; a failed build keeps the newest PDF on screen with the errors above it.

## Boundaries

- The rule for which documents belong in the workbench and the link from a document to its thread are shared with the desktop, not defined here

## Where to change

- Change how the page follows file changes or shows build errors: `src/frontend/features/mobile/workbench/DocumentScreen.tsx`
- Change how the agent is told which document a message is about: `src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`DocumentChatSheet.tsx`](workbench/DocumentChatSheet.tsx.md) | The chat about a workbench document on the phone, as a sheet that slides over the document. |
| [`DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)       | The phone's page for one workbench document: Markdown or the built LaTeX PDF, read-only, with its chat. |
| [`WorkbenchList.tsx`](workbench/WorkbenchList.tsx.md)         | The phone's list of workbench documents, Markdown and LaTeX, grouped by project. |
| [`WorkbenchTabs.tsx`](workbench/WorkbenchTabs.tsx.md)         | The two lists of the phone's workbench channel as tabs: documents (`/m/workbench`) and canvases (`/m/canvases`), each… |

## Entry points

- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md) — Phone page of a workbench document

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/files/`](files.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/m/canvases/`](../../app/m/canvases.md)
- [`src/frontend/app/m/document/`](../../app/m/document.md)
- [`src/frontend/app/m/workbench/`](../../app/m/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkbenchTabs`](workbench/WorkbenchTabs.tsx.md#interface-WorkbenchTabs) | function | ×2 | ×2 |  | `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` |
| [`DocumentScreen`](workbench/DocumentScreen.tsx.md#interface-DocumentScreen) | function | ×1 | ×1 | One workbench document by its listed path (stored key or disk path). | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:47-114` |
| [`WorkbenchList`](workbench/WorkbenchList.tsx.md#interface-WorkbenchList) | function | ×1 | ×1 | Every active project's workbench documents and the LaTeX in its linked folder, grouped by project. | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:60-82` |

**`WorkbenchTabs`** · `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchTabs({ current }: { current: string })
```

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:47-114` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

One workbench document by its listed path (stored key or disk path).

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:60-82` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```

Every active project's workbench documents and the LaTeX in its linked folder, grouped by project.
