# `src/frontend/features/chat/attachToComposer.ts`

?

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/chat/composer/ChatInput.tsx`](composer/ChatInput.tsx.md)
- [`src/frontend/lib/backend/references.ts`](../../lib/backend/references.ts.md)

## Imported by

- [`src/frontend/features/chat/useFilePicker.ts`](useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](useProjectDocuments.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`attachToComposer`](#interface-attachToComposer) | function | ×2 | ×2 | Read `path` as a live reference (busy through `track`) and stage it on the composer; a failed read leaves the composer… | `src/frontend/features/chat/attachToComposer.ts:6-10` |

<a id="interface-attachToComposer"></a>

**`attachToComposer`** · `src/frontend/features/chat/attachToComposer.ts:6-10` · function · ×2 files · ×2 uses

```ts
export async function attachToComposer(chatInputRef: RefObject<ChatInputHandle | null>, track: <T>(work: () => Promise<T>) => Promise<T>, path: string): Promise<void>
```

Read `path` as a live reference (busy through `track`) and stage it on the composer; a failed read leaves the composer unchanged.
