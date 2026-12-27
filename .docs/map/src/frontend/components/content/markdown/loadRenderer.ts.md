# `src/frontend/components/content/markdown/loadRenderer.ts`

Loads the markdown renderer on demand and names the properties it takes.

Consumes:
- The renderer module, which registers itself here when it runs

Provides:
- A store of the loaded renderer for `useSyncExternalStore`
- An early load call; a failed load is retried by the next call

State:
- The renderer and the pending load, in module memory

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../../features/pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileLinks`](#interface-FileLinks) | interface | ×11 | ×18 | Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. | `src/frontend/components/content/markdown/loadRenderer.ts:7-11` |
| [`loadMarkdownRenderer`](#interface-loadMarkdownRenderer) | function | ×4 | ×4 | Load the renderer unless it is there; a load that failed is tried again by the next call. | `src/frontend/components/content/markdown/loadRenderer.ts:52-55` |
| [`MarkdownProps`](#interface-MarkdownProps) | interface | ×2 | ×2 |  | `src/frontend/components/content/markdown/loadRenderer.ts:13-32` |
| [`paddedStyle`](#interface-paddedStyle) | function | ×2 | ×2 | The root's `style` with `padding`. Above and below, the space a line of text has over its letters is taken off, so all… | `src/frontend/components/content/markdown/loadRenderer.ts:35-39` |
| [`currentMarkdownRenderer`](#interface-currentMarkdownRenderer) | constant | ×1 | ×2 |  | `src/frontend/components/content/markdown/loadRenderer.ts:62` |
| [`provideMarkdownRenderer`](#interface-provideMarkdownRenderer) | function | ×1 | ×1 | The renderer's module hands itself over here once it runs. | `src/frontend/components/content/markdown/loadRenderer.ts:46-49` |
| [`subscribeMarkdownRenderer`](#interface-subscribeMarkdownRenderer) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/loadRenderer.ts:57-60` |

<a id="interface-FileLinks"></a>

**`FileLinks`** · `src/frontend/components/content/markdown/loadRenderer.ts:7-11` · interface · ×11 files · ×18 uses

```ts
export interface FileLinks
```

Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path.

<a id="interface-loadMarkdownRenderer"></a>

**`loadMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:52-55` · function · ×4 files · ×4 uses

```ts
export function loadMarkdownRenderer(): void
```

Load the renderer unless it is there; a load that failed is tried again by the next call.

<a id="interface-MarkdownProps"></a>

**`MarkdownProps`** · `src/frontend/components/content/markdown/loadRenderer.ts:13-32` · interface · ×2 files · ×2 uses

```ts
export interface MarkdownProps
```

<a id="interface-paddedStyle"></a>

**`paddedStyle`** · `src/frontend/components/content/markdown/loadRenderer.ts:35-39` · function · ×2 files · ×2 uses

```ts
export function paddedStyle(style: CSSProperties | undefined, padding: number | undefined): CSSProperties | undefined
```

The root's `style` with `padding`. Above and below, the space a line of text has over its letters is taken off, so all sides look alike.

<a id="interface-currentMarkdownRenderer"></a>

**`currentMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:62` · constant · ×1 files · ×2 uses

```ts
export const currentMarkdownRenderer
```

<a id="interface-provideMarkdownRenderer"></a>

**`provideMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:46-49` · function · ×1 files · ×1 uses

```ts
export function provideMarkdownRenderer(component: ComponentType<MarkdownProps>): void
```

The renderer's module hands itself over here once it runs.

<a id="interface-subscribeMarkdownRenderer"></a>

**`subscribeMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function subscribeMarkdownRenderer(listener: () => void): () => void
```
