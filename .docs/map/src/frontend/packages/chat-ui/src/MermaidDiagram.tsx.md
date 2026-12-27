# `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`

Draws a mermaid code fence as a diagram in the app's colors.

A streamed fence grows every frame, so its source shows as a code block until it rests for a moment and is drawn then, inside a frame the host supplies for panning and zooming. The wait is decided here for mind maps too.

Consumes:
- The mermaid library and its math plugin, loaded with the first diagram because they are large
- The role colours of the active theme on the root element and the page's `--font-sans`
- A `Frame` component from the host

Provides:
- The diagram in the host's frame, with the fenced source handed to the frame
- The source as a code block while it grows and when mermaid rejects it
- The wait before a diagram is drawn: none for the source it mounted with, 150 ms of rest for a changed one

Invariants:
- Mermaid renders run one at a time across the page, on the main thread
- Each render gets a fresh id
- Mermaid's strict security level stays on, because its svg goes into the page as raw HTML
- A queued render that was superseded before it began is skipped
- The `theme` prop must match the page's theme: a change of it draws again

State:
- A module-level promise queue that serializes all renders

Facts:
- Mermaid measures labels on a canvas, which ignores a CSS variable as font: it gets the resolved family
- On a theme switch the diagram in the old colors stays until the new one is drawn

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/diagramFrame.ts`](diagramFrame.ts.md)
- [`src/frontend/packages/chat-ui/src/fenceCode.ts`](fenceCode.ts.md)
- [`src/frontend/packages/chat-ui/src/themeColors.ts`](themeColors.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/diagramPrint.ts`](diagramPrint.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MermaidDiagram`](#interface-MermaidDiagram) | function | ×2 | ×1 | A mermaid fence rendered to SVG in the host's color scheme, the source as a code block while it grows or when it fails.… | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:100-136` |
| [`enqueueMermaidRender`](#interface-enqueueMermaidRender) | function | ×1 | ×1 | `code` as an SVG in the colors of `colorOf`; `id` must be fresh. Rejects when mermaid cannot draw it. | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:63-90` |
| [`naturalSize`](#interface-naturalSize) | function | ×1 | ×1 | The size mermaid laid the diagram out for, from the drawing's `viewBox`. | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:93-97` |
| [`useDrawDelayMs`](#interface-useDrawDelayMs) | function | ×1 | ×1 | How long `code` must rest before it is drawn: not at all for the code the component mounted with. | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:21-24` |

<a id="interface-MermaidDiagram"></a>

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:100-136` · function · ×2 files · ×1 uses

```tsx
export function MermaidDiagram({ code, theme, paletteKey, Frame }: { code: string; theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame })
```

A mermaid fence rendered to SVG in the host's color scheme, the source as a code block while it grows or when it fails. Styled by `code.css`.

<a id="interface-enqueueMermaidRender"></a>

**`enqueueMermaidRender`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:63-90` · function · ×1 files · ×1 uses

```tsx
export function enqueueMermaidRender(id: string, code: string, theme: ColorScheme, signal: AbortSignal, colorOf: RoleColor = roleColor): Promise<string>
```

`code` as an SVG in the colors of `colorOf`; `id` must be fresh. Rejects when mermaid cannot draw it.

<a id="interface-naturalSize"></a>

**`naturalSize`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:93-97` · function · ×1 files · ×1 uses

```tsx
export function naturalSize(svg: string): { width: number; height: number }
```

The size mermaid laid the diagram out for, from the drawing's `viewBox`.

<a id="interface-useDrawDelayMs"></a>

**`useDrawDelayMs`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:21-24` · function · ×1 files · ×1 uses

```tsx
export function useDrawDelayMs(code: string): number
```

How long `code` must rest before it is drawn: not at all for the code the component mounted with.
