# `src/frontend/features/conversation/tools/htmlOutput.tsx`

Registers the `text/html` tool output renderer: output that is a full HTML document, or that holds ```html fences,…

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/HtmlFrame.tsx`](HtmlFrame.tsx.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](renderers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HTML_OUTPUT_KIND`](#interface-HTML_OUTPUT_KIND) | constant | ×0 | ×0 |  | `src/frontend/features/conversation/tools/htmlOutput.tsx:12` |
| [`renderHtmlOutput`](#interface-renderHtmlOutput) | function | ×0 | ×0 | The `text/html` output renderer: a frame for a full document, frames and text for fenced HTML, else `next()`. | `src/frontend/features/conversation/tools/htmlOutput.tsx:37-49` |

<a id="interface-HTML_OUTPUT_KIND"></a>

**`HTML_OUTPUT_KIND`** · `src/frontend/features/conversation/tools/htmlOutput.tsx:12` · constant · ×0 files · ×0 uses

```tsx
export const HTML_OUTPUT_KIND
```

<a id="interface-renderHtmlOutput"></a>

**`renderHtmlOutput`** · `src/frontend/features/conversation/tools/htmlOutput.tsx:37-49` · function · ×0 files · ×0 uses

```tsx
export function renderHtmlOutput(content: string, next: () => ReactNode): ReactNode
```

The `text/html` output renderer: a frame for a full document, frames and text for fenced HTML, else `next()`.
