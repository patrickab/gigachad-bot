# `src/frontend/components/ui/ErrorBoundary.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../../app/_components/App.tsx.md)
- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](../../features/factory/FactorySurface.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../../features/pi/useThreadFactory.tsx.md)
- [`src/frontend/features/plugins/PluginTab.tsx`](../../features/plugins/PluginTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ErrorBoundary`](#interface-ErrorBoundary) | class | ×6 | ×14 | Catches a render error in its subtree and shows a quiet fallback: the message and a button that remounts the children. | `src/frontend/components/ui/ErrorBoundary.tsx:16-46` |

<a id="interface-ErrorBoundary"></a>

**`ErrorBoundary`** · `src/frontend/components/ui/ErrorBoundary.tsx:16-46` · class · ×6 files · ×14 uses

```tsx
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState>
```

Catches a render error in its subtree and shows a quiet fallback: the message and a button that remounts the children.
