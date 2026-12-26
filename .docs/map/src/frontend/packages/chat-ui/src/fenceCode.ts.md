# `src/frontend/packages/chat-ui/src/fenceCode.ts`

Markdown code fences for the package's diagram blocks and the app's copy and quote code.

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fenceCode`](#interface-fenceCode) | function | ×9 | ×10 | Fence `code` with a backtick run longer than any run inside it. | `src/frontend/packages/chat-ui/src/fenceCode.ts:5-9` |

<a id="interface-fenceCode"></a>

**`fenceCode`** · `src/frontend/packages/chat-ui/src/fenceCode.ts:5-9` · function · ×9 files · ×10 uses

```ts
export function fenceCode(language: string, code: string): string
```

Fence `code` with a backtick run longer than any run inside it.
