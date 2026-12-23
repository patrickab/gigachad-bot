# `src/frontend/features/pi/BrowserPanel.tsx`

The thread's browser as a pinned tab of the tab's file panel (`PinnedPanel`, a portal), contract session-browser.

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
