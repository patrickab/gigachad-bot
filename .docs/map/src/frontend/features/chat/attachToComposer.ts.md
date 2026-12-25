# `src/frontend/features/chat/attachToComposer.ts`

Attaches an existing file to the chat composer as a live reference to its source.

The one step shared by the file picker and the document picker once a file is chosen.

Consumes:
- The composer's handle and the caller's busy tracking

Provides:
- A staged reference attachment for the next message

Facts:
- A failed read is swallowed: the composer stays unchanged and the user sees no error

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/chat/useFilePicker.ts`](useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](useProjectDocuments.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`attachToComposer`](#interface-attachToComposer) | function | ×2 | ×2 | Read `path` as a live reference (busy through `track`) and stage it on the composer; a failed read leaves the composer… | `src/frontend/features/chat/attachToComposer.ts:7-11` |

<a id="interface-attachToComposer"></a>

**`attachToComposer`** · `src/frontend/features/chat/attachToComposer.ts:7-11` · function · ×2 files · ×2 uses

```ts
export async function attachToComposer(chatInputRef: RefObject<ChatInputHandle | null>, track: <T>(work: () => Promise<T>) => Promise<T>, path: string): Promise<void>
```

Read `path` as a live reference (busy through `track`) and stage it on the composer; a failed read leaves the composer unchanged.
