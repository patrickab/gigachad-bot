# `src/frontend/features/editor/diff/useDiffLayout.ts`

Decides whether a diff is shown unified or side by side, from the user's setting and the pane width

Consumes:
- The per-user `diff_layout` setting
- The width of the diff's scroll container, observed live

Provides:
- The chosen layout, a setter that stores it for the user, and the resolved side-by-side flag

Facts:
- Auto shows side by side from a pane width of 1100 pixels
- The observer is attached once per container ref, so the container element must exist at mount and must not be replaced
- Without ResizeObserver, auto resolves to unified

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/lib/settings/userSettings.ts`](../../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LAYOUTS`](#interface-LAYOUTS) | constant | ×2 | ×2 |  | `src/frontend/features/editor/diff/useDiffLayout.ts:4` |
| [`useDiffLayout`](#interface-useDiffLayout) | function | ×2 | ×2 | The per-user `diff_layout` setting, with auto resolved from the pane's width. | `src/frontend/features/editor/diff/useDiffLayout.ts:9-20` |

<a id="interface-LAYOUTS"></a>

**`LAYOUTS`** · `src/frontend/features/editor/diff/useDiffLayout.ts:4` · constant · ×2 files · ×2 uses

```ts
export const LAYOUTS
```

<a id="interface-useDiffLayout"></a>

**`useDiffLayout`** · `src/frontend/features/editor/diff/useDiffLayout.ts:9-20` · function · ×2 files · ×2 uses

```ts
export function useDiffLayout(container: RefObject<HTMLElement | null>)
```

The per-user `diff_layout` setting, with auto resolved from the pane's width.
