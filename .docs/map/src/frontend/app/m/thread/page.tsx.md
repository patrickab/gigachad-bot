# `src/frontend/app/m/thread/page.tsx`

The phone page `/m/thread` that shows one agent session as a live conversation.
Entry: Phone agent thread page `/m/thread?id=`

Consumes:
- The `id` parameter: the agent thread's id
- The live state of the thread, for its title

Provides:
- The thread under its own title, with a way back to the sessions list

Facts:
- The page selects only the title from the live state, so streamed output does not re-render the frame
- The screen is not keyed by thread id, unlike the chat page's by its history file
- Reading the address parameters needs the Suspense boundary, because the page is statically exported

## Directory

- [`src/frontend/app/m/thread/`](../thread.md)

## Imports

- [`src/frontend/features/mobile/MobileScreen.tsx`](../../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../../../features/mobile/routes.ts.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../../../features/mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../../../features/threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/m/thread/page.tsx:39-45` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/m/thread/page.tsx:39-45` · function · ×0 files · ×0 uses

```tsx
export default function MobileThreadPage()
```
