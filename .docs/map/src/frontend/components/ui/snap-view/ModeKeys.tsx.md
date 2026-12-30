# `src/frontend/components/ui/snap-view/ModeKeys.tsx`

Handles the modes' keyboard: Alt and a letter toggles one, arrows walk its list, Escape steps out.

Consumes:
- The sidebar tool kinds with their Alt keys and the mode operations

Provides:
- Focus moves into the mode's list on opening and returns to where it was on leaving
- One Escape does the first that applies: uncover the center, close the front tab's stage view, leave the mode, step out of the tab's item

Facts:
- Escape is left alone when a menu, dialog, field or running turn took it first, or when it comes from a floating window

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/center.ts`](../center.ts.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](sidebarTools.ts.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../../app/_components/AppChrome.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../../features/pi/PiComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModeKeys`](#interface-ModeKeys) | function | ×1 | ×1 | `repoInFront` names the checkout of the project in front when no session tells it. | `src/frontend/components/ui/snap-view/ModeKeys.tsx:44-80` |
| [`isInWindow`](#interface-isInWindow) | function | ×1 | ×1 | Whether `target` lies in a floating window, whose Escape is its own. | `src/frontend/components/ui/snap-view/ModeKeys.tsx:18-22` |

<a id="interface-ModeKeys"></a>

**`ModeKeys`** · `src/frontend/components/ui/snap-view/ModeKeys.tsx:44-80` · function · ×1 files · ×1 uses

```tsx
export function ModeKeys({ isEnabled, repoInFront }: { isEnabled: boolean; repoInFront: () => string | null })
```

`repoInFront` names the checkout of the project in front when no session tells it.

<a id="interface-isInWindow"></a>

**`isInWindow`** · `src/frontend/components/ui/snap-view/ModeKeys.tsx:18-22` · function · ×1 files · ×1 uses

```tsx
export function isInWindow(target: EventTarget | null): boolean
```

Whether `target` lies in a floating window, whose Escape is its own.
