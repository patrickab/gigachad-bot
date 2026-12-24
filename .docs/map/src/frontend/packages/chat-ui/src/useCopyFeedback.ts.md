# `src/frontend/packages/chat-ui/src/useCopyFeedback.ts`

Copies text to the clipboard and briefly reports success, for copy buttons that show a check mark.

Consumes:
- The browser's asynchronous clipboard API

Provides:
- A copied flag that is true for 1.5 seconds after a successful copy

Facts:
- A refused copy is silent: the button simply shows no check mark
- Where `navigator.clipboard` is missing the click throws; there is no fallback

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCopyFeedback`](#interface-useCopyFeedback) | function | ×2 | ×2 | Copies `text` to the clipboard and reports `copied` for a moment afterwards. | `src/frontend/packages/chat-ui/src/useCopyFeedback.ts:8-20` |

<a id="interface-useCopyFeedback"></a>

**`useCopyFeedback`** · `src/frontend/packages/chat-ui/src/useCopyFeedback.ts:8-20` · function · ×2 files · ×2 uses

```ts
export function useCopyFeedback(text: string): { copied: boolean; copy: () => void }
```

Copies `text` to the clipboard and reports `copied` for a moment afterwards.
