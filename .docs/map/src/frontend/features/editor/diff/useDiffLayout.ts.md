# `src/frontend/features/editor/diff/useDiffLayout.ts`

Decides whether a diff is shown unified or side by side, from the user's setting and the pane width.

Consumes:
- The per-user `diff_layout` setting
- The content width, without padding, of the diff's scroll container, observed live

Provides:
- The chosen layout, a setter that stores it for the user, and the resolved side-by-side flag
- In auto the flag is null until the pane is measured, before the first paint, so the caller draws no lines twice

Facts:
- Auto shows side by side from a pane width of 1100 pixels
- A hidden pane measures 0 and keeps the layout it had
- The observer is attached once per container ref, so the container element must exist at mount and must not be replaced

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/lib/settings/userSettings.ts`](../../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LAYOUTS`](#interface-LAYOUTS) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/useDiffLayout.ts:5` |
| [`useDiffLayout`](#interface-useDiffLayout) | function | ×1 | ×1 | `split` is null until the pane is measured, before the first paint: lines drawn earlier would be drawn twice. | `src/frontend/features/editor/diff/useDiffLayout.ts:15-32` |

<a id="interface-LAYOUTS"></a>

**`LAYOUTS`** · `src/frontend/features/editor/diff/useDiffLayout.ts:5` · constant · ×1 files · ×1 uses

```ts
export const LAYOUTS
```

<a id="interface-useDiffLayout"></a>

**`useDiffLayout`** · `src/frontend/features/editor/diff/useDiffLayout.ts:15-32` · function · ×1 files · ×1 uses

```ts
export function useDiffLayout(container: RefObject<HTMLElement | null>)
```

`split` is null until the pane is measured, before the first paint: lines drawn earlier would be drawn twice.
