# `src/frontend/hooks/useSelectionAction.ts`

React hooks that track the text selected inside a container, for a floating action beside the selection

Consumes:
- A caller-supplied reader that turns the container's current selection into a value, or rejects it with null

Provides:
- A live variant that follows the selection while it is made and drops the value as soon as the reader rejects it
- A release variant that reads once the pointer or key is released, keeps the value when a later read is rejected and drops it when the selection collapses
- Both clear the value on scroll and resize, which would strand the floating action

Facts:
- In the release variant a release counts only when the selection changed since the last one, so clicking a scrollbar brings no action back
- Scroll is caught in the capture phase, so scrolling any nested element clears the selection too

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](useEventListener.ts.md)

## Imported by

- [`src/frontend/components/content/passages/Passages.tsx`](../components/content/passages/Passages.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../features/editor/diff/DiffSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lastLineBounds`](#interface-lastLineBounds) | function | ×1 | ×2 | Bounds of the last line `range` selects, where a floating action goes. | `src/frontend/hooks/useSelectionAction.ts:9-11` |
| [`useLiveSelection`](#interface-useLiveSelection) | function | ×1 | ×1 | The selection as `read` answers it while it is being made, null as soon as `read` rejects it. | `src/frontend/hooks/useSelectionAction.ts:29-35` |
| [`useReleasedSelection`](#interface-useReleasedSelection) | function | ×1 | ×1 | The selection once the pointer or key that made it is released. It stays when `read` rejects a later one, and goes when… | `src/frontend/hooks/useSelectionAction.ts:38-53` |

<a id="interface-lastLineBounds"></a>

**`lastLineBounds`** · `src/frontend/hooks/useSelectionAction.ts:9-11` · function · ×1 files · ×2 uses

```ts
export function lastLineBounds(range: Range): DOMRect
```

Bounds of the last line `range` selects, where a floating action goes.

<a id="interface-useLiveSelection"></a>

**`useLiveSelection`** · `src/frontend/hooks/useSelectionAction.ts:29-35` · function · ×1 files · ×1 uses

```ts
export function useLiveSelection<T>(containerRef: RefObject<HTMLElement | null>, read: (container: HTMLElement) => T | null): SelectionAction<T>
```

The selection as `read` answers it while it is being made, null as soon as `read` rejects it.

<a id="interface-useReleasedSelection"></a>

**`useReleasedSelection`** · `src/frontend/hooks/useSelectionAction.ts:38-53` · function · ×1 files · ×1 uses

```ts
export function useReleasedSelection<T>(containerRef: RefObject<HTMLElement | null>, read: (container: HTMLElement) => T | null): SelectionAction<T>
```

The selection once the pointer or key that made it is released. It stays when `read` rejects a later one, and goes when it collapses.
