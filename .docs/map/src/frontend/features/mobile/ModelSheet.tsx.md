# `src/frontend/features/mobile/ModelSheet.tsx`

The phone's model picker: a button showing the current model that opens a searchable sheet of models.

Consumes:
- Model groups and the current value from the caller; it has no catalog of its own

Provides:
- One picker for agent threads and chats, with thinking levels on top where the caller offers them
- Picking the current value again reports no change

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/features/mobile/ui.tsx`](ui.tsx.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](chat/ChatModelPicker.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](thread/ThreadModelPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelSheet`](#interface-ModelSheet) | function | ×2 | ×2 |  | `src/frontend/features/mobile/ModelSheet.tsx:25-38` |
| [`ModelGroup`](#interface-ModelGroup) | interface | ×1 | ×1 |  | `src/frontend/features/mobile/ModelSheet.tsx:10-13` |

<a id="interface-ModelSheet"></a>

**`ModelSheet`** · `src/frontend/features/mobile/ModelSheet.tsx:25-38` · function · ×2 files · ×2 uses

```tsx
export function ModelSheet({ groups, value, label, disabled, onChange, thinking }: ModelSheetProps)
```

<a id="interface-ModelGroup"></a>

**`ModelGroup`** · `src/frontend/features/mobile/ModelSheet.tsx:10-13` · interface · ×1 files · ×1 uses

```tsx
export interface ModelGroup
```
