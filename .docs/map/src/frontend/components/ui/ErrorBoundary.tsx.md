# `src/frontend/components/ui/ErrorBoundary.tsx`

Catches a crash while drawing a part of the app and shows a message with a reload button in its place.

It keeps one broken tab from taking the whole app down. The fallback also names the components where it broke, so a screenshot of it is enough to act on.

Provides:
- A fallback that remounts the children on click
- The full error and component stack in the browser console

State:
- The caught error and its location, until reset

Facts:
- Resetting only renders the children again: a cause outside them brings the fallback straight back

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../../app/_components/App.tsx.md)
- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](snap-view/SnapContent.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](../../features/factory/FactorySurface.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../../features/pi/useThreadFactory.tsx.md)
- [`src/frontend/features/plugins/PluginTab.tsx`](../../features/plugins/PluginTab.tsx.md)
- [`src/frontend/features/store/StoreWindow.tsx`](../../features/store/StoreWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ErrorBoundary`](#interface-ErrorBoundary) | class | ×8 | ×18 | Catches a render error in its subtree and shows a quiet fallback: the message and a button that remounts the children. | `src/frontend/components/ui/ErrorBoundary.tsx:16-46` |

<a id="interface-ErrorBoundary"></a>

**`ErrorBoundary`** · `src/frontend/components/ui/ErrorBoundary.tsx:16-46` · class · ×8 files · ×18 uses

```tsx
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState>
```

Catches a render error in its subtree and shows a quiet fallback: the message and a button that remounts the children.
