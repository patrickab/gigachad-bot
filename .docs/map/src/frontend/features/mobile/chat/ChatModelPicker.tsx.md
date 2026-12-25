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

- [`src/frontend/features/mobile/ModelSheet.tsx`](../ModelSheet.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../../lib/models.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](ChatConversation.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../new/NewSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatModelPicker`](#interface-ChatModelPicker) | function | ×2 | ×2 | `catalog` is undefined while it loads. | `src/frontend/features/mobile/chat/ChatModelPicker.tsx:25-31` |
| [`servedModel`](#interface-servedModel) | function | ×2 | ×2 | `model` while the catalog loads or when it serves it, else null: a remembered model may be gone. | `src/frontend/features/mobile/chat/ChatModelPicker.tsx:19-22` |

<a id="interface-ChatModelPicker"></a>

**`ChatModelPicker`** · `src/frontend/features/mobile/chat/ChatModelPicker.tsx:25-31` · function · ×2 files · ×2 uses

```tsx
export function ChatModelPicker({ catalog, current, onChange }: {
  catalog: ModelsResponse | undefined
  current: string | null
  onChange: (model: string) => void
})
```

`catalog` is undefined while it loads.

<a id="interface-servedModel"></a>

**`servedModel`** · `src/frontend/features/mobile/chat/ChatModelPicker.tsx:19-22` · function · ×2 files · ×2 uses

```tsx
export function servedModel(catalog: ModelsResponse | undefined, model: string | null): string | null
```

`model` while the catalog loads or when it serves it, else null: a remembered model may be gone.
