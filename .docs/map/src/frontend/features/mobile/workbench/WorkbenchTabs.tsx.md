# `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx`

Tabs that switch the phone between its list of documents and its list of canvases.

Consumes:
- The phone's route addresses and its screen trail

Provides:
- The Documents and Canvases tabs with the current one marked

Facts:
- Switching replaces the current screen instead of adding one; tapping the current tab does nothing

## Directory

- [`src/frontend/features/mobile/workbench/`](../workbench.md)

## Imports

- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/screenTrail.ts`](../screenTrail.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/canvases/page.tsx`](../../../app/m/canvases/page.tsx.md)
- [`src/frontend/app/m/workbench/page.tsx`](../../../app/m/workbench/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkbenchTabs`](#interface-WorkbenchTabs) | function | ×2 | ×2 |  | `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` |

<a id="interface-WorkbenchTabs"></a>

**`WorkbenchTabs`** · `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchTabs({ current }: { current: string })
```
