# `src/frontend/lib/copyText.ts`

Copying text to the clipboard from any page, used by the terminals.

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
