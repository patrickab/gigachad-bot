# `src/frontend/features/pi/useThreadFindings.tsx`

Shows the problems recorded by exploration runs for a thread or its repository in a tab of the file panel.

Consumes:
- The exploration list and the chosen exploration's findings as one Markdown text
- The session ids of the thread, for the local scope

Provides:
- A Findings launcher and a panel that switches between the thread's own findings and the repository's

State:
- The local or global scope is a device setting; the chosen exploration and last read live in the view

Facts:
- While the panel is shown in the active tab it reads the list and the whole overview again every 10 s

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
