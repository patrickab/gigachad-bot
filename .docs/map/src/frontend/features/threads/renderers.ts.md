# `src/frontend/features/threads/renderers.ts`

The registry through which features add their own rendering for special items in an agent thread's transcript.

Agent programs (harnesses) emit items only they know, such as messages from a Pi extension, and the app adds parts meant only for people, such as shell output. Features register how to draw them here, which keeps that drawing out of the thread view; the view still recognises Pi's `custom/` items itself.

Provides:
- Harness items are matched by harness and item type together; the last registration that matches wins
- A renderer can hand an item back to the default rendering by returning `next()`

State:
- Both registries are module-level and live as long as the page

Facts:
- Registering happens as a side effect of importing the feature's module: if nothing imports it, its items fall back to the default rendering
- `next()` leads to the caller's default, not to an earlier registration
- Parts for people are matched by tool name alone, and a second registration of a tool replaces the first

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/ShellOutput.tsx`](../pi/ShellOutput.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/openFile.tsx`](../pi/openFile.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](../pi/renderers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HarnessItem`](#interface-HarnessItem) | type | ×2 | ×2 |  | `src/frontend/features/threads/renderers.ts:6` |
| [`registerItemRenderer`](#interface-registerItemRenderer) | function | ×2 | ×2 | Render harness items matching `match` with `render`, ahead of every earlier registration. | `src/frontend/features/threads/renderers.ts:26-28` |
| [`registerUiPartRenderer`](#interface-registerUiPartRenderer) | function | ×2 | ×6 | Render the app's own output of `tool` with `render`, in place of an earlier registration. | `src/frontend/features/threads/renderers.ts:37-39` |
| [`UiPartItem`](#interface-UiPartItem) | type | ×1 | ×1 |  | `src/frontend/features/threads/renderers.ts:7` |
| [`renderHarnessItem`](#interface-renderHarnessItem) | function | ×1 | ×1 | `item` as its renderer draws it, `fallback()` without one. | `src/frontend/features/threads/renderers.ts:31-34` |
| [`renderUiPart`](#interface-renderUiPart) | function | ×1 | ×1 | `part` as its renderer draws it, `fallback()` without one. | `src/frontend/features/threads/renderers.ts:42-45` |
| [`ItemMatch`](#interface-ItemMatch) | interface | ×0 | ×0 |  | `src/frontend/features/threads/renderers.ts:9-12` |
| [`ItemRenderer`](#interface-ItemRenderer) | type | ×0 | ×0 | Draws an item, or answers `next()` for the default display. | `src/frontend/features/threads/renderers.ts:15` |
| [`UiPartRenderer`](#interface-UiPartRenderer) | type | ×0 | ×0 |  | `src/frontend/features/threads/renderers.ts:16` |

<a id="interface-HarnessItem"></a>

**`HarnessItem`** · `src/frontend/features/threads/renderers.ts:6` · type · ×2 files · ×2 uses

```ts
export type HarnessItem
```

<a id="interface-registerItemRenderer"></a>

**`registerItemRenderer`** · `src/frontend/features/threads/renderers.ts:26-28` · function · ×2 files · ×2 uses

```ts
export function registerItemRenderer(match: ItemMatch, render: ItemRenderer): void
```

Render harness items matching `match` with `render`, ahead of every earlier registration.

<a id="interface-registerUiPartRenderer"></a>

**`registerUiPartRenderer`** · `src/frontend/features/threads/renderers.ts:37-39` · function · ×2 files · ×6 uses

```ts
export function registerUiPartRenderer(tool: string, render: UiPartRenderer): void
```

Render the app's own output of `tool` with `render`, in place of an earlier registration.

<a id="interface-UiPartItem"></a>

**`UiPartItem`** · `src/frontend/features/threads/renderers.ts:7` · type · ×1 files · ×1 uses

```ts
export type UiPartItem
```

<a id="interface-renderHarnessItem"></a>

**`renderHarnessItem`** · `src/frontend/features/threads/renderers.ts:31-34` · function · ×1 files · ×1 uses

```ts
export function renderHarnessItem(item: HarnessItem, fallback: () => ReactNode): ReactNode
```

`item` as its renderer draws it, `fallback()` without one.

<a id="interface-renderUiPart"></a>

**`renderUiPart`** · `src/frontend/features/threads/renderers.ts:42-45` · function · ×1 files · ×1 uses

```ts
export function renderUiPart(part: UiPartItem, fallback: () => ReactNode): ReactNode
```

`part` as its renderer draws it, `fallback()` without one.

<a id="interface-ItemMatch"></a>

**`ItemMatch`** · `src/frontend/features/threads/renderers.ts:9-12` · interface · ×0 files · ×0 uses

```ts
export interface ItemMatch
```

<a id="interface-ItemRenderer"></a>

**`ItemRenderer`** · `src/frontend/features/threads/renderers.ts:15` · type · ×0 files · ×0 uses

```ts
export type ItemRenderer
```

Draws an item, or answers `next()` for the default display.

<a id="interface-UiPartRenderer"></a>

**`UiPartRenderer`** · `src/frontend/features/threads/renderers.ts:16` · type · ×0 files · ×0 uses

```ts
export type UiPartRenderer
```
