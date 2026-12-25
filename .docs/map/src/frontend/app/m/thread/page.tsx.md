# `src/frontend/app/m/thread/page.tsx`

The phone page `/m/thread` that shows one agent session as a live conversation.
Entry: Phone agent thread page `/m/thread?id=`

Consumes:
- The `id` parameter: the agent thread's id

Provides:
- The thread's screen, or a notice with a way back to the sessions list when the address names no thread

Facts:
- The screen is keyed by the thread id, so another thread's address starts with fresh state
- Reading the address parameters needs the Suspense boundary, because the page is statically exported

## Directory

- [`src/frontend/app/m/thread/`](../thread.md)

## Imports

- [`src/frontend/features/mobile/MobileScreen.tsx`](../../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../../../features/mobile/routes.ts.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../../../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../../../features/mobile/ui.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/m/thread/page.tsx:18-20` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/m/thread/page.tsx:18-20` · function · ×0 files · ×0 uses

```tsx
export default function MobileThreadPage()
```
