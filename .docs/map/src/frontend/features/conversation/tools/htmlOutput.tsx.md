# `src/frontend/features/conversation/tools/htmlOutput.tsx`

Shows tool output that is HTML in a sandboxed frame instead of as text; the app does not load it at present.

It covers output that is a whole HTML document or holds fenced html blocks, keeping the text around a fence as text. It plugs into the tool rows' output renderers, but no app module imports it and no tool row asks the output renderers, so only its tests run it.

Consumes:
- The sandboxed HTML frame component

Provides:
- A text/html output renderer, registered as a side effect of importing the file

Invariants:
- Only a leading doctype or html tag, or an explicit html fence, counts as HTML, so a diff of an HTML file or a log line with a tag stays text

Facts:
- To take effect it needs both an import in the app and a tool row that renders its output through the output renderers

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
