# `src/frontend/components/ui/snap-view/detachDrag.ts`

Drags a view out of its tab, side panel or sidebar so that it pops free as a floating window.

Consumes:
- The shared pointer capture and tracking

Provides:
- The press handler of a detach handle
- A store of the view still held, which the opening window takes over

State:
- The held view in a module store

Facts:
- The click that follows a resisted pull is swallowed, or it would take the view out after all
- The root element takes over the pointer, as popping free removes the pressed handle

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/magnet.ts`](magnet.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/lib/pointer.ts`](../../../lib/pointer.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/FloatViewButton.tsx`](../../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/components/ui/snap-view/Ledge.tsx`](Ledge.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](Stage.tsx.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDetachDrag`](#interface-useDetachDrag) | function | ×6 | ×8 | The press handler of a handle that takes a view out of its place. Once it popped free, `onDetach` opens its window at… | `src/frontend/components/ui/snap-view/detachDrag.ts:83-125` |
| [`freeDrag`](#interface-freeDrag) | constant | ×1 | ×3 |  | `src/frontend/components/ui/snap-view/detachDrag.ts:26` |
| [`swallowNextClick`](#interface-swallowNextClick) | function | ×1 | ×1 | Call it when a drag ends: the release also clicks the handle. | `src/frontend/components/ui/snap-view/detachDrag.ts:64-68` |
| [`FreeDrag`](#interface-FreeDrag) | interface | ×0 | ×0 | A view that popped free and is still held; the window that opens for it carries the drag on. | `src/frontend/components/ui/snap-view/detachDrag.ts:16-24` |

<a id="interface-useDetachDrag"></a>

**`useDetachDrag`** · `src/frontend/components/ui/snap-view/detachDrag.ts:83-125` · function · ×6 files · ×8 uses

```ts
export function useDetachDrag({ subject, id }: { subject: string; id?: string }, onDetach: (rect: SnapRect) => string | null | Promise<string | null>): (event: ReactPointerEvent<HTMLElement>) => void
```

The press handler of a handle that takes a view out of its place. Once it popped free, `onDetach` opens its window at the given place and answers the view's id, null when nothing opened.

- `id` is the open view's, undefined for one that is not open yet
- `subject` names what the handle takes out: another one, or unmounting, ends the drag before that

<a id="interface-freeDrag"></a>

**`freeDrag`** · `src/frontend/components/ui/snap-view/detachDrag.ts:26` · constant · ×1 files · ×3 uses

```ts
export const freeDrag
```

<a id="interface-swallowNextClick"></a>

**`swallowNextClick`** · `src/frontend/components/ui/snap-view/detachDrag.ts:64-68` · function · ×1 files · ×1 uses

```ts
export function swallowNextClick()
```

Call it when a drag ends: the release also clicks the handle.

<a id="interface-FreeDrag"></a>

**`FreeDrag`** · `src/frontend/components/ui/snap-view/detachDrag.ts:16-24` · interface · ×0 files · ×0 uses

```ts
export interface FreeDrag
```

A view that popped free and is still held; the window that opens for it carries the drag on.
