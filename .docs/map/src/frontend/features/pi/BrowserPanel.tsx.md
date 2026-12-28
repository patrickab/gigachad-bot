# `src/frontend/features/pi/BrowserPanel.tsx`

File panel tab showing the agent's live browser, where the user can take control and send mouse and keyboard input.

The user watches the page an agent has open, sees who holds control and can take it over. The panel only draws and forwards input; the connection, the frames and the control state come from the thread's browser hook.

Consumes:
- The thread's browser view: canvas ref it draws frames into, connection and control status, open pages, and the input, control and viewport senders
- The app-wide meaning of `data-owns-keys`: capture-phase shortcuts, which run before any listener on the canvas, leave the element's keys alone

Provides:
- Reports whether its stage has a size; the caller streams only while it has one and the file panel shows the tab
- Requests a page viewport that follows the panel's aspect ratio, debounced, at least 960 px wide and rounded to a step
- The id of its pinned tab, by which the caller asks the file panel whether the tab is shown

Invariants:
- Input is sent only while this view holds control
- The canvas carries `data-owns-keys` only while control is held; without control the app's shortcuts act on its keys
- Mouse positions are converted from the canvas's CSS size to page coordinates before sending
- The same canvas element must stay mounted: before the first frame it is hidden, not left out, since it holds the drawn page and the key listeners

State:
- The measured stage size, kept by a ResizeObserver

Facts:
- Key and mouse events are sent without modifier flags, and every key event is default-prevented, so the host's paste event does not fire on the canvas
- There are no touch handlers, no address bar and no way to navigate or switch pages from the panel
- A size alone does not mean the tab can be seen: a hidden pinned tab or app tab is display none and measures 0x0, but a collapsed file panel keeps its content's width
- Keys are taken by native listeners on the canvas that stop the event: React's root can be the document, where a synthetic stopPropagation comes too late for the tab shortcuts

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](useThreadBrowser.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadBrowser.tsx`](useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROWSER_TAB_ID`](#interface-BROWSER_TAB_ID) | constant | ×1 | ×3 |  | `src/frontend/features/pi/BrowserPanel.tsx:22` |
| [`BrowserTab`](#interface-BrowserTab) | function | ×1 | ×1 | The browser as a tab of the file panel. | `src/frontend/features/pi/BrowserPanel.tsx:215-221` |
| [`PANEL_BUTTON_CLASS`](#interface-PANEL_BUTTON_CLASS) | constant | ×1 | ×1 |  | `src/frontend/features/pi/BrowserPanel.tsx:30` |
| [`BrowserPanel`](#interface-BrowserPanel) | function | ×0 | ×0 | The thread's browser: status and control on top, the live page below, fitted to the panel. | `src/frontend/features/pi/BrowserPanel.tsx:187-212` |

<a id="interface-BROWSER_TAB_ID"></a>

**`BROWSER_TAB_ID`** · `src/frontend/features/pi/BrowserPanel.tsx:22` · constant · ×1 files · ×3 uses

```tsx
export const BROWSER_TAB_ID
```

<a id="interface-BrowserTab"></a>

**`BrowserTab`** · `src/frontend/features/pi/BrowserPanel.tsx:215-221` · function · ×1 files · ×1 uses

```tsx
export function BrowserTab({ isActing, onClose, revealKey, ...props }: BrowserProps & { isActing: boolean; onClose: () => void; revealKey: string | null })
```

The browser as a tab of the file panel.

<a id="interface-PANEL_BUTTON_CLASS"></a>

**`PANEL_BUTTON_CLASS`** · `src/frontend/features/pi/BrowserPanel.tsx:30` · constant · ×1 files · ×1 uses

```tsx
export const PANEL_BUTTON_CLASS
```

<a id="interface-BrowserPanel"></a>

**`BrowserPanel`** · `src/frontend/features/pi/BrowserPanel.tsx:187-212` · function · ×0 files · ×0 uses

```tsx
export function BrowserPanel({ browser, onShownChange, pageButton }: BrowserProps)
```

The thread's browser: status and control on top, the live page below, fitted to the panel.
