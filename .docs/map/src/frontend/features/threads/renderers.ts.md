# `src/frontend/features/threads/renderers.ts`

The thread view's extension points for harness items (contract thread-view-docked): native React UI for a…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/FoldedContext.tsx`](../pi/FoldedContext.tsx.md)
- [`src/frontend/features/pi/ShellOutput.tsx`](../pi/ShellOutput.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/openFile.tsx`](../pi/openFile.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](../pi/renderers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HarnessItem`](#interface-HarnessItem) | type | ×3 | ×4 |  | `src/frontend/features/threads/renderers.ts:10` |
| [`registerItemRenderer`](#interface-registerItemRenderer) | function | ×3 | ×3 | Render harness items matching `match` with `render`, ahead of every earlier registration. | `src/frontend/features/threads/renderers.ts:30-32` |
| [`UiPartItem`](#interface-UiPartItem) | type | ×1 | ×1 |  | `src/frontend/features/threads/renderers.ts:11` |
| [`registerUiPartRenderer`](#interface-registerUiPartRenderer) | function | ×1 | ×1 | Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool. | `src/frontend/features/threads/renderers.ts:41-43` |
| [`renderHarnessItem`](#interface-renderHarnessItem) | function | ×1 | ×1 | `item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:35-38` |
| [`renderUiPart`](#interface-renderUiPart) | function | ×1 | ×1 | `part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:46-49` |
| [`ItemMatch`](#interface-ItemMatch) | interface | ×0 | ×0 |  | `src/frontend/features/threads/renderers.ts:13-16` |
| [`ItemRenderer`](#interface-ItemRenderer) | type | ×0 | ×0 |  | `src/frontend/features/threads/renderers.ts:18` |
| [`UiPartRenderer`](#interface-UiPartRenderer) | type | ×0 | ×0 |  | `src/frontend/features/threads/renderers.ts:19` |

<a id="interface-HarnessItem"></a>

**`HarnessItem`** · `src/frontend/features/threads/renderers.ts:10` · type · ×3 files · ×4 uses

```ts
export type HarnessItem
```

<a id="interface-registerItemRenderer"></a>

**`registerItemRenderer`** · `src/frontend/features/threads/renderers.ts:30-32` · function · ×3 files · ×3 uses

```ts
export function registerItemRenderer(match: ItemMatch, render: ItemRenderer): void
```

Render harness items matching `match` with `render`, ahead of every earlier registration.

<a id="interface-UiPartItem"></a>

**`UiPartItem`** · `src/frontend/features/threads/renderers.ts:11` · type · ×1 files · ×1 uses

```ts
export type UiPartItem
```

<a id="interface-registerUiPartRenderer"></a>

**`registerUiPartRenderer`** · `src/frontend/features/threads/renderers.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function registerUiPartRenderer(tool: string, render: UiPartRenderer): void
```

Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool.

<a id="interface-renderHarnessItem"></a>

**`renderHarnessItem`** · `src/frontend/features/threads/renderers.ts:35-38` · function · ×1 files · ×1 uses

```ts
export function renderHarnessItem(item: HarnessItem, fallback: () => ReactNode): ReactNode
```

`item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one.

<a id="interface-renderUiPart"></a>

**`renderUiPart`** · `src/frontend/features/threads/renderers.ts:46-49` · function · ×1 files · ×1 uses

```ts
export function renderUiPart(part: UiPartItem, fallback: () => ReactNode): ReactNode
```

`part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one.

<a id="interface-ItemMatch"></a>

**`ItemMatch`** · `src/frontend/features/threads/renderers.ts:13-16` · interface · ×0 files · ×0 uses

```ts
export interface ItemMatch
```

<a id="interface-ItemRenderer"></a>

**`ItemRenderer`** · `src/frontend/features/threads/renderers.ts:18` · type · ×0 files · ×0 uses

```ts
export type ItemRenderer
```

<a id="interface-UiPartRenderer"></a>

**`UiPartRenderer`** · `src/frontend/features/threads/renderers.ts:19` · type · ×0 files · ×0 uses

```ts
export type UiPartRenderer
```
