# `src/frontend/app/m/new/page.tsx`

The phone page `/m/new` that starts a new agent session, chat or factory task.

Consumes:
- The optional address parameters `kind`, `repo` and `text`

Provides:
- The new-session screen prefilled from the address; an unknown or missing kind means an agent session

Facts:
- Reading the address parameters needs the Suspense boundary, because the page is statically exported

## Directory

- [`src/frontend/app/m/new/`](../new.md)

## Imports

- [`src/frontend/features/mobile/new/NewSession.tsx`](../../../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../../../features/mobile/routes.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/m/new/page.tsx:18-20` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/m/new/page.tsx:18-20` · function · ×0 files · ×0 uses

```tsx
export default function MobileNewPage()
```
