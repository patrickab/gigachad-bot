# `src/frontend/features/chat/messages/SandboxOutputElement.tsx`

Shows one result of code the chat's tools ran: an interactive figure, image, text or a download link.

Consumes:
- A sandbox output listing one or more media types with stored assets

Provides:
- The richest rendering available for the output

Facts:
- The order decides what shows: Plotly figure, image, PDF link, text, then a plain download link
- A figure whose text is not valid JSON falls back to the next rendering instead of failing

## Directory

- [`src/frontend/features/chat/messages/`](../messages.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../../../components/content/MissingFile.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../../components/content/PlotElement.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../toolRenderers.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxOutputElement`](#interface-SandboxOutputElement) | constant | ×1 | ×1 |  | `src/frontend/features/chat/messages/SandboxOutputElement.tsx:83` |

<a id="interface-SandboxOutputElement"></a>

**`SandboxOutputElement`** · `src/frontend/features/chat/messages/SandboxOutputElement.tsx:83` · constant · ×1 files · ×1 uses

```tsx
export const SandboxOutputElement
```
