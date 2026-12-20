# `src/frontend/features/pi/useThreadBrowser.tsx`

A thread's browser in the Pi tab (contract session-browser, "Frontend panel"): the `Browser` pinned tab of the file…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/BrowserPanel.tsx`](BrowserPanel.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/BrowserPanel.tsx`](BrowserPanel.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrowserView`](#interface-BrowserView) | interface | ×1 | ×3 | What the browser panel shows and does. | `src/frontend/features/pi/useThreadBrowser.tsx:29-39` |
| [`DeviceSize`](#interface-DeviceSize) | interface | ×1 | ×6 |  | `src/frontend/features/pi/useThreadBrowser.tsx:23-26` |
| [`useThreadBrowser`](#interface-useThreadBrowser) | function | ×1 | ×1 |  | `src/frontend/features/pi/useThreadBrowser.tsx:104-107` |
| [`ThreadBrowser`](#interface-ThreadBrowser) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useThreadBrowser.tsx:18-21` |

<a id="interface-BrowserView"></a>

**`BrowserView`** · `src/frontend/features/pi/useThreadBrowser.tsx:29-39` · interface · ×1 files · ×3 uses

```tsx
export interface BrowserView
```

What the browser panel shows and does.

<a id="interface-DeviceSize"></a>

**`DeviceSize`** · `src/frontend/features/pi/useThreadBrowser.tsx:23-26` · interface · ×1 files · ×6 uses

```tsx
export interface DeviceSize
```

<a id="interface-useThreadBrowser"></a>

**`useThreadBrowser`** · `src/frontend/features/pi/useThreadBrowser.tsx:104-107` · function · ×1 files · ×1 uses

```tsx
export function useThreadBrowser(threadId: string): ThreadBrowser
```

<a id="interface-ThreadBrowser"></a>

**`ThreadBrowser`** · `src/frontend/features/pi/useThreadBrowser.tsx:18-21` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadBrowser
```
