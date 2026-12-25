# `src/frontend/features/pi/useThreadFindings.tsx`

The findings of a thread's repository in the Pi tab: the top bar's Findings button and the pinned panel it opens.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadFindings`](#interface-useThreadFindings) | function | ×1 | ×1 | The Findings panel of a thread whose folder is `repo`, closed until its button is clicked. | `src/frontend/features/pi/useThreadFindings.tsx:78-91` |
| [`FindingsView`](#interface-FindingsView) | function | ×0 | ×0 |  | `src/frontend/features/pi/useThreadFindings.tsx:40-75` |

<a id="interface-useThreadFindings"></a>

**`useThreadFindings`** · `src/frontend/features/pi/useThreadFindings.tsx:78-91` · function · ×1 files · ×1 uses

```tsx
export function useThreadFindings(repo: string): { panel: ReactNode; openButton: ReactNode }
```

The Findings panel of a thread whose folder is `repo`, closed until its button is clicked.

<a id="interface-FindingsView"></a>

**`FindingsView`** · `src/frontend/features/pi/useThreadFindings.tsx:40-75` · function · ×0 files · ×0 uses

```tsx
export function FindingsView({ repo }: { repo: string })
```
