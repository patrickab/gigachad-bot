# `src/frontend/features/pi/findings/Finding.tsx`

One finding of the Findings panel: its row, its explanation below it, and its details once opened.

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](../../conversation/tools/DiffView.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/findings/FindingActions.tsx`](FindingActions.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/findings/FindingSections.tsx`](FindingSections.tsx.md)
- [`src/frontend/features/pi/useThreadFindings.tsx`](../useThreadFindings.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Finding`](#interface-Finding) | function | ×1 | ×1 |  | `src/frontend/features/pi/findings/Finding.tsx:43-80` |
| [`FindingList`](#interface-FindingList) | function | ×1 | ×3 |  | `src/frontend/features/pi/findings/Finding.tsx:35-41` |
| [`FindingsFolderContext`](#interface-FindingsFolderContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/findings/Finding.tsx:30` |
| [`FindingsFolder`](#interface-FindingsFolder) | interface | ×0 | ×0 |  | `src/frontend/features/pi/findings/Finding.tsx:23-28` |

<a id="interface-Finding"></a>

**`Finding`** · `src/frontend/features/pi/findings/Finding.tsx:43-80` · function · ×1 files · ×1 uses

```tsx
export function Finding({ finding, isClosed = false }: { finding: FindingHead; isClosed?: boolean })
```

<a id="interface-FindingList"></a>

**`FindingList`** · `src/frontend/features/pi/findings/Finding.tsx:35-41` · function · ×1 files · ×3 uses

```tsx
export function FindingList({ findings, isClosed, className }: { findings: readonly FindingHead[]; isClosed?: boolean; className?: string })
```

<a id="interface-FindingsFolderContext"></a>

**`FindingsFolderContext`** · `src/frontend/features/pi/findings/Finding.tsx:30` · constant · ×1 files · ×2 uses

```tsx
export const FindingsFolderContext
```

<a id="interface-FindingsFolder"></a>

**`FindingsFolder`** · `src/frontend/features/pi/findings/Finding.tsx:23-28` · interface · ×0 files · ×0 uses

```tsx
export interface FindingsFolder
```
