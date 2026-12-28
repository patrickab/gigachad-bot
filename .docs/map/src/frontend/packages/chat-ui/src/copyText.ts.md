# `src/frontend/packages/chat-ui/src/copyText.ts`

Copies text to the clipboard, also on pages served over plain http.

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/lib/copyText.ts`](../../../lib/copyText.ts.md)
- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`copyText`](#interface-copyText) | function | ×11 | ×11 | Rejects when the text could not be copied. | `src/frontend/packages/chat-ui/src/copyText.ts:4-12` |

<a id="interface-copyText"></a>

**`copyText`** · `src/frontend/packages/chat-ui/src/copyText.ts:4-12` · function · ×11 files · ×11 uses

```ts
export async function copyText(text: string): Promise<void>
```

Rejects when the text could not be copied.
