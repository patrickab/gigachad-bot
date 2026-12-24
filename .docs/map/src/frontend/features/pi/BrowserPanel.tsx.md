# `src/frontend/features/pi/BrowserPanel.tsx`

File panel tab showing the agent's live browser, where the user can take control and send mouse and keyboard input.

The user watches the page an agent has open, sees who holds control and can take it over. The panel only draws and forwards input; the connection, the frames and the control state come from the thread's browser hook.

Consumes:
- The thread's browser view: canvas ref it draws frames into, connection and control status, open pages, and the input, control and viewport senders

Provides:
- Reports whether the panel has a size, by which the caller streams: a hidden tab stops the stream, a collapsed file panel does not
- Requests a page viewport that follows the panel's aspect ratio, debounced, at least desktop width and rounded to a step

Invariants:
- Input is sent only while this view holds control
- Mouse positions are converted from the canvas's CSS size to page coordinates before sending
- The same canvas element must stay mounted: before the first frame it is hidden, not left out, since it holds the drawn page

State:
- The measured stage size, kept by a ResizeObserver

Facts:
- Visibility is read from the panel's own size: a hidden pinned tab is display none and measures 0x0
- While in control the browser's default action of every key pressed on the canvas is prevented, but the event still reaches the app's document and window shortcuts: Tab also switches the app's tab
- The list of open pages is for display only; pages cannot be switched from here

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](useThreadBrowser.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadBrowser.tsx`](useThreadBrowser.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrowserTab`](#interface-BrowserTab) | function | ×1 | ×1 | The browser as a tab of the file panel. | `src/frontend/features/pi/BrowserPanel.tsx:193-199` |
| [`BrowserPanel`](#interface-BrowserPanel) | function | ×0 | ×0 | The thread's browser: status and control on top, the live page below, fitted to the panel. | `src/frontend/features/pi/BrowserPanel.tsx:171-190` |

<a id="interface-BrowserTab"></a>

**`BrowserTab`** · `src/frontend/features/pi/BrowserPanel.tsx:193-199` · function · ×1 files · ×1 uses

```tsx
export function BrowserTab({ isActing, ...props }: BrowserProps & { isActing: boolean })
```

The browser as a tab of the file panel.

<a id="interface-BrowserPanel"></a>

**`BrowserPanel`** · `src/frontend/features/pi/BrowserPanel.tsx:171-190` · function · ×0 files · ×0 uses

```tsx
export function BrowserPanel({ browser, onShownChange }: BrowserProps)
```

The thread's browser: status and control on top, the live page below, fitted to the panel.
