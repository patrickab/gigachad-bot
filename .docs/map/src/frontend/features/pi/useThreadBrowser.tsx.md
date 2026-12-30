# `src/frontend/features/pi/useThreadBrowser.tsx`

Shows the web browser an agent is using as a live panel tab that the user can watch and take control of.

Agents can drive a browser through a tool. The thread's file panel gets an Agent tab when a browser call runs, or when the user clicks its Browser tab, which is there once the thread called the tool; the Agent tab streams the page's picture from the backend and sends the user's input back.

Consumes:
- The thread's browser stream: frames, open pages, control status and connection state
- The thread's transcript, to see whether the browser tool was ever called and whether a call is running
- Whether the file panel shows the tab and is not collapsed

Provides:
- One node for the thread view's side area, holding the panel's lasting Browser tab and the Agent tab while open
- The connection, page list and input functions the browser panel draws from
- The plain key `b` toggles the Browser tab once the thread called the browser tool

Invariants:
- The stream is open only while the browser panel reports a size and the file panel shows its tab, not collapsed
- Frames are drawn straight into the canvas and never become React state; only a changed page size re-renders

State:
- Who opened the tab, the agent or the user, or that it is closed
- The wanted page size is kept outside the connection and sent again when the stream reopens

Facts:
- Both visibility checks are needed: the measured size covers a hidden app tab, which the file panel knows nothing of, and `usePanelTabShown` covers a collapsed panel, which keeps its content's width
- A tab closed by the user during a turn is not reopened by further browser calls of that turn
- Browser calls are recognised by `isBrowserTool` of `lib/domain/threads`, which the transcript's screenshot display uses too
- Whether the agent is acting is read from the transcript, because the stream is closed while the tab is hidden
- The transcript is read in a component of its own, so streamed text does not re-render the thread tab

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](BrowserPanel.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../../hooks/usePlainKeys.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/BrowserPanel.tsx`](BrowserPanel.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrowserView`](#interface-BrowserView) | interface | ×2 | ×3 |  | `src/frontend/features/pi/useThreadBrowser.tsx:22-40` |
| [`PageButton`](#interface-PageButton) | type | ×2 | ×2 | What the user can do with the page the agent is on, given its address and how to read its state. | `src/frontend/features/pi/useThreadBrowser.tsx:145` |
| [`DeviceSize`](#interface-DeviceSize) | interface | ×1 | ×6 |  | `src/frontend/features/pi/useThreadBrowser.tsx:17-20` |
| [`useThreadBrowser`](#interface-useThreadBrowser) | function | ×1 | ×1 | The thread's browser for the file panel: its tab while it is active and, while open, its content. | `src/frontend/features/pi/useThreadBrowser.tsx:201-208` |

<a id="interface-BrowserView"></a>

**`BrowserView`** · `src/frontend/features/pi/useThreadBrowser.tsx:22-40` · interface · ×2 files · ×3 uses

```tsx
export interface BrowserView
```

<a id="interface-PageButton"></a>

**`PageButton`** · `src/frontend/features/pi/useThreadBrowser.tsx:145` · type · ×2 files · ×2 uses

```tsx
export type PageButton
```

What the user can do with the page the agent is on, given its address and how to read its state.

<a id="interface-DeviceSize"></a>

**`DeviceSize`** · `src/frontend/features/pi/useThreadBrowser.tsx:17-20` · interface · ×1 files · ×6 uses

```tsx
export interface DeviceSize
```

<a id="interface-useThreadBrowser"></a>

**`useThreadBrowser`** · `src/frontend/features/pi/useThreadBrowser.tsx:201-208` · function · ×1 files · ×1 uses

```tsx
export function useThreadBrowser(threadId: string, pageButton?: PageButton): ReactNode
```

The thread's browser for the file panel: its tab while it is active and, while open, its content.
