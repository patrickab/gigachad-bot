# `src/frontend/features/mobile/chat/ChatModelPicker.tsx`

Lets the phone user choose which model answers a chat, grouped by provider.

Consumes:
- The picker groups of the model catalog from the shared model helpers: served models, saved provider order

Provides:
- The model sheet of a phone chat and of a new session
- Tells whether a remembered model is still served; one that is gone counts as none

Facts:
- A current model missing from the catalog still shows but cannot be picked again
- Rows of a Pi provider read `<provider>/<model>`, unlike the desktop picker, which drops the provider

## Directory

- [`src/frontend/features/mobile/chat/`](../chat.md)

## Imports

- [`src/frontend/features/mobile/ModelSheet.tsx`](../ModelSheet.tsx.md)
- [`src/frontend/hooks/usePreviewModels.ts`](../../../hooks/usePreviewModels.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../../lib/models.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](ChatConversation.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../new/NewSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatModelPicker`](#interface-ChatModelPicker) | function | ×2 | ×2 | `catalog` is undefined while it loads. | `src/frontend/features/mobile/chat/ChatModelPicker.tsx:14-24` |

<a id="interface-ChatModelPicker"></a>

**`ChatModelPicker`** · `src/frontend/features/mobile/chat/ChatModelPicker.tsx:14-24` · function · ×2 files · ×2 uses

```tsx
export function ChatModelPicker({ catalog, current, onChange }: {
  catalog: ModelsResponse | undefined
  current: string | null
  onChange: (model: string) => void
})
```

`catalog` is undefined while it loads.
