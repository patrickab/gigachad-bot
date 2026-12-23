# `src/frontend/features/conversation/tools/htmlOutput.tsx`

Registers a text/html tool-output renderer that shows HTML documents or ```html fences in a sandboxed frame.

Registers itself as a side effect of import, but no module imports it, and renderToolOutput (the only consumer of the output-renderer registry) has no caller outside tests.

Consumes:
- HtmlFrame
- registerOutputRenderer from ./renderers

Provides:
- HTML_OUTPUT_KIND
- renderHtmlOutput

Facts:
- No non-test importer; only __tests__/htmlOutput.test.tsx imports it
- The call of renderToolOutput was removed from the tool rows when the Pi session runtime went (commit b3afdf36)

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../../components/content/HtmlFrame.tsx.md)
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
