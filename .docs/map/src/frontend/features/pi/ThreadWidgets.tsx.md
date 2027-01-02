# `src/frontend/features/pi/ThreadWidgets.tsx`

Shows the HTML widgets and files an agent presents to the user, as transcript rows and tabs of the file panel.

An agent can show a small HTML page it wrote or a file of its working directory. Each appears as a row in the conversation that opens a tab beside it, and a newer widget version updates the open tab. Plots and written notes get rows of their own here too.

Consumes:
- UI-only thread parts for widgets, shown files, plots, written notes and widget errors, read from the thread's live state
- The sandboxed frame for untrusted HTML, and the backend's sandboxed page for a widget in its own browser tab
- The editor's file view, to draw a shown file and float it in a window of its own

Provides:
- A wrapper around a thread's view that holds the opened panel tabs
- The transcript rows for these part types, registered when the module is imported

Invariants:
- Widget HTML is untrusted: it is shown only in the sandboxed frame or through the sandboxed page address

State:
- The open tabs, in memory; the widgets themselves are parts of the thread

Facts:
- A panel tab draws only the newest version of a widget
- A widget version or file opens by itself only when it arrives after the parts the thread was loaded with, while its app tab is active and the page visible
- A failed error report is dropped silently
- The file preview is loaded on demand, which keeps Neovim and the notebook sync out of the start page's bundle

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../components/content/HtmlFrame.tsx.md)
- [`src/frontend/components/content/VisualActions.tsx`](../../components/content/VisualActions.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](../../components/ui/snap-view/detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../editor/snapViews.tsx.md)
- [`src/frontend/features/threads/ThreadPlot.tsx`](../threads/ThreadPlot.tsx.md)
- [`src/frontend/features/threads/renderers.ts`](../threads/renderers.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../zettelkasten/snapZettelkastenView.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadWidgets`](#interface-ThreadWidgets) | function | ×1 | ×2 | `children` (the thread's view) with the tabs of its widgets and files. One that arrives while the user looks at the… | `src/frontend/features/pi/ThreadWidgets.tsx:79-112` |

<a id="interface-ThreadWidgets"></a>

**`ThreadWidgets`** · `src/frontend/features/pi/ThreadWidgets.tsx:79-112` · function · ×1 files · ×2 uses

```tsx
export function ThreadWidgets({ threadId, children }: { threadId: string; children: ReactNode })
```

`children` (the thread's view) with the tabs of its widgets and files. One that arrives while the user looks at the thread opens by itself.
