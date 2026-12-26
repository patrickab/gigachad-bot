# `src/frontend/features/pi/findings/FindingSections.tsx`

The sections of the Findings panel, drawn from one answer of the backend (contract findings-panel).

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/pi/findings/Finding.tsx`](Finding.tsx.md)
- [`src/frontend/features/pi/findings/FindingActions.tsx`](FindingActions.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadFindings.tsx`](../useThreadFindings.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CategoryOverview`](#interface-CategoryOverview) | function | ×1 | ×1 | What became of the reported findings per category, collapsed. | `src/frontend/features/pi/findings/FindingSections.tsx:168-190` |
| [`CollapsedFindings`](#interface-CollapsedFindings) | function | ×1 | ×2 | A section behind one line with its number, nothing when it is empty; the medium one is open findings, the other closed… | `src/frontend/features/pi/findings/FindingSections.tsx:74-105` |
| [`ExploredFindings`](#interface-ExploredFindings) | function | ×1 | ×1 | The shown exploration's open findings: category, then gain, then complexity. | `src/frontend/features/pi/findings/FindingSections.tsx:108-137` |
| [`ImportantFindings`](#interface-ImportantFindings) | function | ×1 | ×1 | The open critical and high ones. One flat list, so a finding whose neighbours change stays open. | `src/frontend/features/pi/findings/FindingSections.tsx:54-71` |

<a id="interface-CategoryOverview"></a>

**`CategoryOverview`** · `src/frontend/features/pi/findings/FindingSections.tsx:168-190` · function · ×1 files · ×1 uses

```tsx
export function CategoryOverview({ categories }: { categories: FindingsPanel["categories"] })
```

What became of the reported findings per category, collapsed.

<a id="interface-CollapsedFindings"></a>

**`CollapsedFindings`** · `src/frontend/features/pi/findings/FindingSections.tsx:74-105` · function · ×1 files · ×2 uses

```tsx
export function CollapsedFindings({ label, name, section, openSections, onOpenSections }: {
  label: string
  name: PanelSection
  section: FindingSection
  openSections: readonly PanelSection[]
  onOpenSections: (sections: readonly PanelSection[]) => void
})
```

A section behind one line with its number, nothing when it is empty; the medium one is open findings, the other closed ones.

<a id="interface-ExploredFindings"></a>

**`ExploredFindings`** · `src/frontend/features/pi/findings/FindingSections.tsx:108-137` · function · ×1 files · ×1 uses

```tsx
export function ExploredFindings({ panel, onChoose }: { panel: FindingsPanel; onChoose: (exploration: string) => void })
```

The shown exploration's open findings: category, then gain, then complexity.

<a id="interface-ImportantFindings"></a>

**`ImportantFindings`** · `src/frontend/features/pi/findings/FindingSections.tsx:54-71` · function · ×1 files · ×1 uses

```tsx
export function ImportantFindings({ section }: { section: FindingSection })
```

The open critical and high ones. One flat list, so a finding whose neighbours change stays open.
