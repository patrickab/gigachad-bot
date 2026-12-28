# `src/frontend/app/m/task/page.tsx`

The phone page that shows one factory task

Consumes:
- The `repo` and `id` address parameters

Provides:
- The task's screen, or a notice with a way back to the factory page

Facts:
- Reading the address parameters needs the Suspense boundary, because the page is statically exported

## Directory

- [`src/frontend/app/m/task/`](../task.md)

## Imports

- [`src/frontend/features/mobile/MobileScreen.tsx`](../../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../../../features/mobile/routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../../../features/mobile/ui.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/m/task/page.tsx:20-22` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/m/task/page.tsx:20-22` · function · ×0 files · ×0 uses

```tsx
export default function MobileTaskPage()
```
