# `src/frontend/features/learn`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`LazyLearn.ts`](learn/LazyLearn.ts.md)                 | ? |
| [`LearnModel.tsx`](learn/LearnModel.tsx.md)             | ? |
| [`LearnPlanButton.tsx`](learn/LearnPlanButton.tsx.md)   | ? |
| [`LearnProvider.tsx`](learn/LearnProvider.tsx.md)       | ? |
| [`LearnSessionLink.tsx`](learn/LearnSessionLink.tsx.md) | ? |
| [`LearnSidebar.tsx`](learn/LearnSidebar.tsx.md)         | The sidebar's learn section: LearnHarness sessions filtered, searched and labelled by state. |
| [`LearnSurface.tsx`](learn/LearnSurface.tsx.md)         | ? |
| [`bridge.ts`](learn/bridge.ts.md)                       | ? |
| [`items.ts`](learn/items.ts.md)                         | ? |
| [`model.ts`](learn/model.ts.md)                         | ? |
| [`useLearnPanels.ts`](learn/useLearnPanels.ts.md)       | ? |
| [`useLearnSessions.ts`](learn/useLearnSessions.ts.md)   | The learn sessions, read on start, on focus and every 15 s while useful. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/settings/`](settings.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/chat/`](chat.md)
- [`src/frontend/features/navigation/`](navigation.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyLearnModelSelector`](learn/LazyLearn.ts.md#interface-LazyLearnModelSelector) | constant | ×1 | ×1 |  | `src/frontend/features/learn/LazyLearn.ts:11-14` |
| [`LazyLearnPlanButton`](learn/LazyLearn.ts.md#interface-LazyLearnPlanButton) | constant | ×1 | ×1 |  | `src/frontend/features/learn/LazyLearn.ts:21-24` |
| [`LazyLearnReasoningSelector`](learn/LazyLearn.ts.md#interface-LazyLearnReasoningSelector) | constant | ×1 | ×1 |  | `src/frontend/features/learn/LazyLearn.ts:16-19` |
| [`LazyLearnSurface`](learn/LazyLearn.ts.md#interface-LazyLearnSurface) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: only a learn tab shows these, a static import would put them in the start… | `src/frontend/features/learn/LazyLearn.ts:6-9` |
| [`LearnProvider`](learn/LearnProvider.tsx.md#interface-LearnProvider) | function | ×1 | ×2 | Own LearnHarness's single frame, shared by every learn tab. | `src/frontend/features/learn/LearnProvider.tsx:124-234` |
| [`LearnSection`](learn/LearnSidebar.tsx.md#interface-LearnSection) | function | ×1 | ×1 | The sidebar's Learn section. | `src/frontend/features/learn/LearnSidebar.tsx:330-357` |
| [`LearnSessionLink`](learn/LearnSessionLink.tsx.md#interface-LearnSessionLink) | function | ×1 | ×1 | A link that shows learn session `sessionId` in a new tab, as a session of project `projectSlug` (null: none). | `src/frontend/features/learn/LearnSessionLink.tsx:8-30` |
| [`useLearnSidebar`](learn/LearnSidebar.tsx.md#interface-useLearnSidebar) | function | ×1 | ×1 | The learn parts of the sidebar, LearnHarness's own sidebar and title bar being hidden in the frame. | `src/frontend/features/learn/LearnSidebar.tsx:158-314` |

**`LazyLearnModelSelector`** · `src/frontend/features/learn/LazyLearn.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyLearnModelSelector
```

**`LazyLearnPlanButton`** · `src/frontend/features/learn/LazyLearn.ts:21-24` · constant · ×1 files · ×1 uses

```ts
export const LazyLearnPlanButton
```

**`LazyLearnReasoningSelector`** · `src/frontend/features/learn/LazyLearn.ts:16-19` · constant · ×1 files · ×1 uses

```ts
export const LazyLearnReasoningSelector
```

**`LazyLearnSurface`** · `src/frontend/features/learn/LazyLearn.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyLearnSurface
```

Own module, like LazyAnnotatedPdfViewer: only a learn tab shows these, a static import would put them in the start page's bundle.

**`LearnProvider`** · `src/frontend/features/learn/LearnProvider.tsx:124-234` · function · ×1 files · ×2 uses

```tsx
export function LearnProvider({ onOpenItem, children }: { onOpenItem: OpenItem; children: ReactNode })
```

Own LearnHarness's single frame, shared by every learn tab.

- Mounted on the first attach and laid over the active learn tab's slot, tabs switch it by message (`bridge.ts`), never by reload
- Host logins only: without a frame URL nothing mounts and no session is read
- Keeps the frame's replayed state for `useLearnFrameState`, hands its events to `useLearnFrameEvent`, drive messages go
  out through `sendToLearnFrame` once `useLearnDrive()` reports a version-matched frame

**`LearnSection`** · `src/frontend/features/learn/LearnSidebar.tsx:330-357` · function · ×1 files · ×1 uses

```tsx
export function LearnSection({ section }: { section: LearnSectionState })
```

The sidebar's Learn section.

**`LearnSessionLink`** · `src/frontend/features/learn/LearnSessionLink.tsx:8-30` · function · ×1 files · ×1 uses

```tsx
export function LearnSessionLink({ sessionId, title, projectSlug }: { sessionId: string; title: string; projectSlug: string | null })
```

A link that shows learn session `sessionId` in a new tab, as a session of project `projectSlug` (null: none).

**`useLearnSidebar`** · `src/frontend/features/learn/LearnSidebar.tsx:158-314` · function · ×1 files · ×1 uses

```tsx
export function useLearnSidebar({ open, projects, sidebar }: {
  open: OpenItem
  projects: readonly { slug: string; name: string }[]
  sidebar: LearnSidebarFrame
}): LearnSidebar
```

The learn parts of the sidebar, LearnHarness's own sidebar and title bar being hidden in the frame.

- Session rows open in the current tab and show the hidden chrome's chip: the row's state ("waiting 5m"), else the
  title bar's practice tag or phase. They rename in place on double-click, their pencil or F2 (also pressed in the frame), delete
  with undo (Knowledge stays), and their menu holds the rest: upstream's Plan popup, coverage with "Extract now",
  Markdown export, delete with the graph traces
- The Learn section starts teaching and practice sessions, opens the knowledge graph and LearnHarness's settings,
  filters by title (LearnHarness's ranking, its Teaching/Practice/All filter, ⌘⇧F in the frame) over every session,
  and lists the frame's background agents, whose details, costs and stop buttons are upstream's own section
