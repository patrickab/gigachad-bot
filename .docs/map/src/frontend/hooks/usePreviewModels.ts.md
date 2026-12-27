# `src/frontend/hooks/usePreviewModels.ts`

The models of a preview (contract preview-model-pin): its calls run on one cheap model until somebody picks another in…

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useResource.ts`](useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/models.ts`](../lib/models.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](../features/mobile/chat/ChatModelPicker.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](../features/mobile/thread/ThreadModelPicker.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePreviewModels`](#interface-usePreviewModels) | function | ×5 | ×5 | How a model menu shows and picks models; outside a preview both are the plain selection. | `src/frontend/hooks/usePreviewModels.ts:22-38` |
| [`PreviewModelMenu`](#interface-PreviewModelMenu) | interface | ×0 | ×0 |  | `src/frontend/hooks/usePreviewModels.ts:14-19` |

<a id="interface-usePreviewModels"></a>

**`usePreviewModels`** · `src/frontend/hooks/usePreviewModels.ts:22-38` · function · ×5 files · ×5 uses

```ts
export function usePreviewModels(): PreviewModelMenu
```

How a model menu shows and picks models; outside a preview both are the plain selection.

<a id="interface-PreviewModelMenu"></a>

**`PreviewModelMenu`** · `src/frontend/hooks/usePreviewModels.ts:14-19` · interface · ×0 files · ×0 uses

```ts
export interface PreviewModelMenu
```
