# `src/frontend/lib/copyText.ts`

Copies text to the clipboard, also on pages served over plain http

Browsers offer the clipboard API only on https or localhost, and the app is also reached over plain http. The terminals, the sign-in dialog and the store's detail view copy through it.

Consumes:
- The browser's clipboard API in a secure context, else `document.execCommand("copy")` on a hidden textarea

Provides:
- A copy that works without the clipboard API and returns no result, so a caller cannot tell whether it succeeded

Facts:
- The header comment names only the terminals as users
- Copy buttons of the chat-ui package use their own hook (`packages/chat-ui/src/useCopyFeedback.ts`), which has no fallback for plain http

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](../features/editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../features/sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/store/StoreDetail.tsx`](../features/store/StoreDetail.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`copyText`](#interface-copyText) | function | ×4 | ×4 | Put `text` on the clipboard. | `src/frontend/lib/copyText.ts:5-11` |

<a id="interface-copyText"></a>

**`copyText`** · `src/frontend/lib/copyText.ts:5-11` · function · ×4 files · ×4 uses

```ts
export function copyText(text: string)
```

Put `text` on the clipboard.
