# `src/frontend/hooks/usePreviewModels.ts`

Makes model menus in a preview show the model that really runs and report the user's picks.

A preview (an extra copy of the app for trying changes) runs model calls on one cheap model until somebody picks another, so its menus show what runs instead of what is stored.

Consumes:
- The preview's model resource and pick call, used only in a preview

Provides:
- What runs for a requested model, and picking one; outside a preview both leave the model unchanged

Facts:
- In a preview the selection runs after the backend was told, also when that failed
- Only the latest pick's answer is stored, as an earlier one may arrive later and lack it
- Until the preview's models are loaded, the requested model is shown

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useResource.ts`](useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/models.ts`](../lib/models.ts.md)
- [`src/frontend/lib/paths.ts`](../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](../features/mobile/chat/ChatModelPicker.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](../features/mobile/thread/ThreadModelPicker.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePreviewModels`](#interface-usePreviewModels) | function | ×5 | ×5 | Outside a preview, shows and picks models unchanged. | `src/frontend/hooks/usePreviewModels.ts:21-37` |
| [`PreviewModelMenu`](#interface-PreviewModelMenu) | interface | ×0 | ×0 |  | `src/frontend/hooks/usePreviewModels.ts:13-18` |

<a id="interface-usePreviewModels"></a>

**`usePreviewModels`** · `src/frontend/hooks/usePreviewModels.ts:21-37` · function · ×5 files · ×5 uses

```ts
export function usePreviewModels(): PreviewModelMenu
```

Outside a preview, shows and picks models unchanged.

<a id="interface-PreviewModelMenu"></a>

**`PreviewModelMenu`** · `src/frontend/hooks/usePreviewModels.ts:13-18` · interface · ×0 files · ×0 uses

```ts
export interface PreviewModelMenu
```
