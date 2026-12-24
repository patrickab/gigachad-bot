# `src/frontend/features/pi/PreviewAppView.tsx`

Full-window view of a thread workspace's live preview, with a slim bar that leads back to gigachad.

Lets the user try the app a thread is building as if it were the running app. It lies over gigachad instead of navigating the window, so gigachad keeps its state underneath and it works the same in the browser and the desktop app.

Consumes:
- The preview's body from the caller, the same one the side panel shows, so restarts and crashes appear here too

Provides:
- A modal layer above the app's own menus and dialogs, but below its click-through grain layer and the desktop app's "Updating…" pill, with a control that returns to gigachad

Invariants:
- Its layer (z-300) must stay above the app's menus, dialogs and skip link, the highest of which is the skip link (z-200)

Facts:
- It does not check which tab is in front: its caller shows it only while the thread's tab is

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imported by

- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewAppView`](#interface-PreviewAppView) | function | ×1 | ×2 |  | `src/frontend/features/pi/PreviewAppView.tsx:16-34` |

<a id="interface-PreviewAppView"></a>

**`PreviewAppView`** · `src/frontend/features/pi/PreviewAppView.tsx:16-34` · function · ×1 files · ×2 uses

```tsx
export function PreviewAppView({ url, onReturn, children }: { url: string | null; onReturn: () => void; children: ReactNode })
```
