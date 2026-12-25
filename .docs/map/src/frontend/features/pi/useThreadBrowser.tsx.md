# `src/frontend/features/pi/useThreadBrowser.tsx`

Shows the web browser an agent is using as a live panel tab that the user can watch and take control of.

Agents can drive a browser through a tool. Once a thread has called that tool, this adds a Browser tab to its file panel, which streams the page's picture from the backend and sends the user's input back.

Consumes:
- The thread's browser stream: frames, open pages, control status and connection state
- The thread's transcript, to see whether the browser tool was ever called and whether a call is running

Provides:
- The panel for the thread view's side area; it renders nothing until the first browser call
- The connection, page list and input functions the browser panel draws from

Invariants:
- The stream is open only while the tab is shown
- Frames are drawn straight into the canvas and never become React state; only a changed page size re-renders

State:
- The wanted page size is kept outside the connection and sent again when the stream reopens

Facts:
- The tool is recognised by its name's ending, since harnesses prefix it differently (`mcp__gigachad__browser`, `gigachad.browser`)
- Whether the agent is acting is read from the transcript, because the stream is closed while the tab is hidden
- The transcript is read in a component of its own, so streamed text does not re-render the thread tab

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](BrowserPanel.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/BrowserPanel.tsx`](BrowserPanel.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrowserView`](#interface-BrowserView) | interface | ×1 | ×3 | What the browser panel shows and does. | `src/frontend/features/pi/useThreadBrowser.tsx:34-50` |
| [`DeviceSize`](#interface-DeviceSize) | interface | ×1 | ×8 |  | `src/frontend/features/pi/useThreadBrowser.tsx:28-31` |
| [`useThreadBrowser`](#interface-useThreadBrowser) | function | ×1 | ×1 |  | `src/frontend/features/pi/useThreadBrowser.tsx:168-176` |
| [`ThreadBrowser`](#interface-ThreadBrowser) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useThreadBrowser.tsx:21-26` |

<a id="interface-BrowserView"></a>

**`BrowserView`** · `src/frontend/features/pi/useThreadBrowser.tsx:34-50` · interface · ×1 files · ×3 uses

```tsx
export interface BrowserView
```

What the browser panel shows and does.

<a id="interface-DeviceSize"></a>

**`DeviceSize`** · `src/frontend/features/pi/useThreadBrowser.tsx:28-31` · interface · ×1 files · ×8 uses

```tsx
export interface DeviceSize
```

<a id="interface-useThreadBrowser"></a>

**`useThreadBrowser`** · `src/frontend/features/pi/useThreadBrowser.tsx:168-176` · function · ×1 files · ×1 uses

```tsx
export function useThreadBrowser(threadId: string): ThreadBrowser
```

<a id="interface-ThreadBrowser"></a>

**`ThreadBrowser`** · `src/frontend/features/pi/useThreadBrowser.tsx:21-26` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadBrowser
```
