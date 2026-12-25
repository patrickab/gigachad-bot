# `src/frontend/features/pi/useThreadFindings.tsx`

The findings of a thread or its whole repository in the Pi tab: the pinned panel and its lasting tab in the file panel.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](useThreadWork.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadFindings`](#interface-useThreadFindings) | function | ×1 | ×1 | The Findings panel of thread `threadId`, whose folder is `repo`, closed until its tab is clicked. | `src/frontend/features/pi/useThreadFindings.tsx:98-111` |
| [`FindingsView`](#interface-FindingsView) | function | ×0 | ×0 | The findings of repository `repo`: those recorded by the sessions `ownIds`, or all, as the switch says. | `src/frontend/features/pi/useThreadFindings.tsx:53-95` |

<a id="interface-useThreadFindings"></a>

**`useThreadFindings`** · `src/frontend/features/pi/useThreadFindings.tsx:98-111` · function · ×1 files · ×1 uses

```tsx
export function useThreadFindings(threadId: string, repo: string): ReactNode
```

The Findings panel of thread `threadId`, whose folder is `repo`, closed until its tab is clicked.

<a id="interface-FindingsView"></a>

**`FindingsView`** · `src/frontend/features/pi/useThreadFindings.tsx:53-95` · function · ×0 files · ×0 uses

```tsx
export function FindingsView({ repo, ownIds }: { repo: string; ownIds: readonly string[] })
```

The findings of repository `repo`: those recorded by the sessions `ownIds`, or all, as the switch says.
