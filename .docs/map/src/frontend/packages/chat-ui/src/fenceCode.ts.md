# `src/frontend/packages/chat-ui/src/fenceCode.ts`

Wraps code in a markdown code fence that backticks inside the code cannot end early.

Provides:
- A fence longer than the longest backtick run in the code, at least three, with one trailing newline of the code dropped

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fenceCode`](#interface-fenceCode) | function | ×9 | ×9 |  | `src/frontend/packages/chat-ui/src/fenceCode.ts:3-7` |

<a id="interface-fenceCode"></a>

**`fenceCode`** · `src/frontend/packages/chat-ui/src/fenceCode.ts:3-7` · function · ×9 files · ×9 uses

```ts
export function fenceCode(language: string, code: string): string
```
