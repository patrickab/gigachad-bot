# `src/frontend/features/pi/session-page/snapSessionLog.tsx`

Registers a session's work and log as views that open beside the chat.

One view holds a picked session's log, the other follows the session in front as the factory mode's companion.

Consumes:
- The snap view system and the thread in front

Provides:
- Opening the log of a session by its row's key and title
- A companion view that shows the front session's log, or says that no session is open
- The log loads lazily and reads only while its view is shown

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../SessionInbox.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/session-page/BriefingPanel.tsx`](BriefingPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`showSessionLog`](#interface-showSessionLog) | constant | ×2 | ×2 |  | `src/frontend/features/pi/session-page/snapSessionLog.tsx:45` |
| [`sessionWorkView`](#interface-sessionWorkView) | constant | ×1 | ×1 | The factory's companion: follows the session in front, so its `path` is "". | `src/frontend/features/pi/session-page/snapSessionLog.tsx:36-43` |

<a id="interface-showSessionLog"></a>

**`showSessionLog`** · `src/frontend/features/pi/session-page/snapSessionLog.tsx:45` · constant · ×2 files · ×2 uses

```tsx
export const showSessionLog
```

<a id="interface-sessionWorkView"></a>

**`sessionWorkView`** · `src/frontend/features/pi/session-page/snapSessionLog.tsx:36-43` · constant · ×1 files · ×1 uses

```tsx
export const sessionWorkView
```

The factory's companion: follows the session in front, so its `path` is "".
