# `src/frontend/components/ui/snap-view/defineSnapView.ts`

The kinds of views that float and snap: a feature describes its view once with `defineSnapView` and opens it anywhere…

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/plugins/snapPluginView.tsx`](../../../features/plugins/snapPluginView.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../../../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openSnapView`](#interface-openSnapView) | function | ×5 | ×5 | Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. | `src/frontend/components/ui/snap-view/defineSnapView.ts:39-41` |
| [`snapViewKind`](#interface-snapViewKind) | function | ×5 | ×7 | The definition of an open view, undefined for one stored by a version that had another kind. | `src/frontend/components/ui/snap-view/defineSnapView.ts:34-36` |
| [`SnapViewKind`](#interface-SnapViewKind) | interface | ×4 | ×4 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:8-24` |
| [`defineSnapView`](#interface-defineSnapView) | function | ×4 | ×7 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:28-31` |

<a id="interface-openSnapView"></a>

**`openSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:39-41` · function · ×5 files · ×5 uses

```ts
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string
```

Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id.

<a id="interface-snapViewKind"></a>

**`snapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:34-36` · function · ×5 files · ×7 uses

```ts
export function snapViewKind(kind: string): SnapViewKind | undefined
```

The definition of an open view, undefined for one stored by a version that had another kind.

<a id="interface-SnapViewKind"></a>

**`SnapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:8-24` · interface · ×4 files · ×4 uses

```ts
export interface SnapViewKind
```

<a id="interface-defineSnapView"></a>

**`defineSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:28-31` · function · ×4 files · ×7 uses

```ts
export function defineSnapView(definition: SnapViewKind): SnapViewKind
```
