# `src/frontend/features/pi/findings/snapFindingsView.tsx`

Registers the findings views: the sidebar overview and each finding's page beside the tab.

Consumes:
- The snap view system (views that float or dock in the sidebar, side panel or a tab) and finding paths

Provides:
- The overview view definition; its contents and the finding page load lazily in the browser

Facts:
- A finding's page is keyed without the closed reason, so reopening keeps the page
- Dismissing from the page closes it

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](FindingsOverview.tsx.md)
- [`src/frontend/features/pi/findings/findingLevels.ts`](findingLevels.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findingsView`](#interface-findingsView) | constant | ×1 | ×1 |  | `src/frontend/features/pi/findings/snapFindingsView.tsx:44-52` |

<a id="interface-findingsView"></a>

**`findingsView`** · `src/frontend/features/pi/findings/snapFindingsView.tsx:44-52` · constant · ×1 files · ×1 uses

```tsx
export const findingsView
```
