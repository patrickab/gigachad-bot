# `src/frontend/features/mobile/MobileScreen.tsx`

The frame of every phone page under `/m` (contract mobile-ui): header with back link, title, actions and the data…

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/components/ui/ConnectionStatus.tsx`](../../components/ui/ConnectionStatus.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](routes.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../../lib/clientSetup.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/canvas/page.tsx`](../../app/m/canvas/page.tsx.md)
- [`src/frontend/app/m/canvases/page.tsx`](../../app/m/canvases/page.tsx.md)
- [`src/frontend/app/m/chat/page.tsx`](../../app/m/chat/page.tsx.md)
- [`src/frontend/app/m/document/page.tsx`](../../app/m/document/page.tsx.md)
- [`src/frontend/app/m/file/page.tsx`](../../app/m/file/page.tsx.md)
- [`src/frontend/app/m/sessions/page.tsx`](../../app/m/sessions/page.tsx.md)
- [`src/frontend/app/m/thread/page.tsx`](../../app/m/thread/page.tsx.md)
- [`src/frontend/app/m/workbench/page.tsx`](../../app/m/workbench/page.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MobileScreen`](#interface-MobileScreen) | function | ×9 | ×24 | One phone page: header, a self-scrolling body, and the channel nav when it has no back link. | `src/frontend/features/mobile/MobileScreen.tsx:36-55` |

<a id="interface-MobileScreen"></a>

**`MobileScreen`** · `src/frontend/features/mobile/MobileScreen.tsx:36-55` · function · ×9 files · ×24 uses

```tsx
export function MobileScreen({ title, back, actions, children }: MobileScreenProps)
```

One phone page: header, a self-scrolling body, and the channel nav when it has no back link.
