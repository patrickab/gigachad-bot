# `src/frontend/features/chat/attachToComposer.ts`

Attaches an existing file to the chat composer as a live reference to its source.

The one step shared by the file picker and the document picker once a file is chosen.

Consumes:
- The composer's handle, the caller's busy tracking and its setter for the composer's notice

Provides:
- A staged reference attachment for the next message
- The wording of a failed attach, naming the file and the cause

Facts:
- A failed read leaves the composer unchanged and is told through the notice setter, which is cleared with an empty text before each attempt

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/useFilePicker.ts`](useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](useProjectDocuments.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`attachToComposer`](#interface-attachToComposer) | function | ×2 | ×2 | `tell` gets an empty notice first, and the cause when the file cannot be read. | `src/frontend/features/chat/attachToComposer.ts:11-24` |
| [`attachFailure`](#interface-attachFailure) | constant | ×1 | ×1 |  | `src/frontend/features/chat/attachToComposer.ts:8` |

<a id="interface-attachToComposer"></a>

**`attachToComposer`** · `src/frontend/features/chat/attachToComposer.ts:11-24` · function · ×2 files · ×2 uses

```ts
export async function attachToComposer(
  chatInputRef: RefObject<ChatInputHandle | null>,
  track: <T>(work: () => Promise<T>) => Promise<T>,
  path: string,
  tell: (notice: string) => void,
): Promise<void>
```

`tell` gets an empty notice first, and the cause when the file cannot be read.

<a id="interface-attachFailure"></a>

**`attachFailure`** · `src/frontend/features/chat/attachToComposer.ts:8` · constant · ×1 files · ×1 uses

```ts
export const attachFailure
```
