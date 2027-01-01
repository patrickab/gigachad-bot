# `src/frontend/hooks/useThemeName.ts`

React hook that tells components whether the light or dark theme is active

The theme is a class on the page's root element. Consumers that need the theme in code, not only in CSS, subscribe to it here.

Consumes:
- The class list of the root element, the only source of the active theme

Provides:
- The theme name, re-rendering only when it flips
- A plain subscription to root class changes for other readers

Facts:
- The server render and hydration assume the dark theme
- The plain subscription fires on every root class change, not only on theme changes

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/palette.ts`](../lib/palette.ts.md)

## Imported by

- [`src/frontend/components/content/MarkdownBlock.tsx`](../components/content/MarkdownBlock.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../features/conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/editor/terminalSlot.ts`](../features/editor/terminalSlot.ts.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../features/notebook/NotebookEditor.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoCanvas.tsx`](../features/pi/repo-map/RepoCanvas.tsx.md)
- [`src/frontend/features/settings/ThemeSection.tsx`](../features/settings/ThemeSection.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../features/settings/ThemeToggle.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThemeName`](#interface-useThemeName) | function | ×12 | ×15 |  | `src/frontend/hooks/useThemeName.ts:13-15` |
| [`subscribeRootClass`](#interface-subscribeRootClass) | function | ×0 | ×0 |  | `src/frontend/hooks/useThemeName.ts:7-11` |

<a id="interface-useThemeName"></a>

**`useThemeName`** · `src/frontend/hooks/useThemeName.ts:13-15` · function · ×12 files · ×15 uses

```ts
export function useThemeName(): ThemeName
```

<a id="interface-subscribeRootClass"></a>

**`subscribeRootClass`** · `src/frontend/hooks/useThemeName.ts:7-11` · function · ×0 files · ×0 uses

```ts
export function subscribeRootClass(onChange: () => void): () => void
```
