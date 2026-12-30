# `src/frontend/lib/copyText.ts`

Gives the app's screens the shared way to copy text to the clipboard, which also works over plain http.

The implementation lives in the chat-ui package, which must not import the app; this file passes it on under the app's own path.

Consumes:
- The clipboard copy of the chat-ui package (`packages/chat-ui/src/copyText.ts`)

Provides:
- A copy that rejects when the text could not be copied, so each caller decides what to show

Facts:
- The terminals ignore the rejection, as they have no button to show a failure on

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/packages/chat-ui/src/copyText.ts`](../packages/chat-ui/src/copyText.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/diagram/PictureFrame.tsx`](../components/diagram/PictureFrame.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../features/editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/ReplacedTexts.tsx`](../features/editor/ReplacedTexts.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../features/editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../features/sharing/ShareButton.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../features/sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/store/StoreDetail.tsx`](../features/store/StoreDetail.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`copyText`](../packages/chat-ui/src/copyText.ts.md#interface-copyText) | re-export | ×9 | ×10 | from src/frontend/packages/chat-ui/src/copyText.ts | `src/frontend/lib/copyText.ts:2` |

<a id="interface-copyText"></a>

**`copyText`** · `src/frontend/lib/copyText.ts:2` · re-export · ×9 files · ×10 uses

Defined in [`src/frontend/packages/chat-ui/src/copyText.ts`](../packages/chat-ui/src/copyText.ts.md#interface-copyText)
