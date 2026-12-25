# `src/frontend/features/pi/ThreadWidgets.tsx`

Shows the HTML widgets and files an agent presents to the user, as transcript rows and tabs of the file panel.

An agent can show a small HTML page it wrote or a file of its working directory. Each appears as a row in the conversation that opens a tab beside it, and a newer widget version updates the open tab. A script error in an open widget is reported to the backend, which hands it to the agent with the next message, up to three different errors per widget version.

Consumes:
- UI-only thread parts for widgets, shown files and widget errors
- The thread's live store, watched for parts that arrive while the tab is open
- The sandboxed frame for untrusted HTML, and the backend's sandboxed page for a widget in its own browser tab

Provides:
- A wrapper around a thread's view that holds the opened panel tabs
- The transcript rows for the three part types, registered when the module is imported

Invariants:
- Widget HTML is untrusted: it is shown only in the sandboxed frame or through the sandboxed page address
- A shown file gets no link to a browser tab: its raw address is on the app's own origin, where an untrusted page would reach the app

State:
- The open tabs are kept in the wrapper, in memory only; the widgets themselves are parts of the thread

Facts:
- A part opens by itself only when its timestamp is later than the mount and the user is looking at the thread; an already loaded thread alone does not tell old parts from new
- Outside the wrapper the rows still show, but cannot open anything
- A failed error report is dropped silently: the agent gets no hint and the transcript no error row
- The file preview loads when the first shown file is opened, which keeps Neovim and the notebook sync out of the start page's bundle

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../components/content/HtmlFrame.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](../../components/ui/snap-view/detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../editor/snapViews.tsx.md)
- [`src/frontend/features/threads/renderers.ts`](../threads/renderers.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadWidgets`](#interface-ThreadWidgets) | function | ×1 | ×2 | `children` (the thread's view) with its widgets: `panel` tabs for the opened ones, and what the rows open them with. | `src/frontend/features/pi/ThreadWidgets.tsx:80-114` |

<a id="interface-ThreadWidgets"></a>

**`ThreadWidgets`** · `src/frontend/features/pi/ThreadWidgets.tsx:80-114` · function · ×1 files · ×2 uses

```tsx
export function ThreadWidgets({ threadId, children }: { threadId: string; children: ReactNode })
```

`children` (the thread's view) with its widgets: `panel` tabs for the opened ones, and what the rows open them with.
