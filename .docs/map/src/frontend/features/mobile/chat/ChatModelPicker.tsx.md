# `src/frontend/features/mobile/chat/ChatModelPicker.tsx`

Lets the phone user choose which model answers a chat, grouped by provider.

Consumes:
- The model catalog with its unavailable models and the saved provider order

Provides:
- Leaves out the models the gateway is known not to serve; while the backend cannot tell, it offers the whole catalog

Facts:
- A current model missing from the catalog still shows but cannot be picked again

## Directory

- [`src/frontend/features/mobile/chat/`](../chat.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../../lib/models.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](ChatConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatModelPicker`](#interface-ChatModelPicker) | function | ×1 | ×1 | `catalog` is undefined while it loads. | `src/frontend/features/mobile/chat/ChatModelPicker.tsx:20-44` |

<a id="interface-ChatModelPicker"></a>

**`ChatModelPicker`** · `src/frontend/features/mobile/chat/ChatModelPicker.tsx:20-44` · function · ×1 files · ×1 uses

```tsx
export function ChatModelPicker({ catalog, current, onChange }: {
  catalog: ModelsResponse | undefined
  current: string | null
  onChange: (model: string) => void
})
```

`catalog` is undefined while it loads.
