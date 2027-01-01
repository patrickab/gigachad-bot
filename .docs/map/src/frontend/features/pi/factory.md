# `src/frontend/features/pi/factory`

Shows the agent factory beside an agent thread: its repository's plans, single entries, analytics and agent docs.

It ties the factory's panel views to the agent thread in front, so that the user can follow and change factory work from the conversation: changes made on an entry's page run as that thread's session, and selected text there can be asked about.

The views are registered as ones that float and dock: the overview sits in the left sidebar and shows the plans of the thread's repository, narrowed for a planning thread to what it owns. An entry's page is addressed by a path naming the record or node, its repository and the thread it is changed from.

## Where to change

- Change which plans the overview shows for a thread: `src/frontend/features/pi/factory/FactoryOverview.tsx`
- Add a factory view or change where one opens: `src/frontend/features/pi/factory/snapFactoryView.tsx`

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`FactoryAnalyticsPage.tsx`](factory/FactoryAnalyticsPage.tsx.md) | The factory's analytics, with the waves of the session in front to pick from. |
| [`FactoryOverview.tsx`](factory/FactoryOverview.tsx.md)           | The sidebar's factory overview for the thread in front: its repository's plans and links to factory pages. |
| [`FactoryPage.tsx`](factory/FactoryPage.tsx.md)                   | The page beside the factory's tree: the graph of the plans it lists. |
| [`ThreadItemPage.tsx`](factory/ThreadItemPage.tsx.md)             | Shows a plan's page or the graph of all plans on behalf of a thread, whose session makes the changes. |
| [`factoryPaths.ts`](factory/factoryPaths.ts.md)                   | Encodes and reads the path of a factory page: which entry, of which repository, changed from which thread. |
| [`openItem.ts`](factory/openItem.ts.md)                           | The one selection of the factory's tree and graph: the entry whose page is open. |
| [`snapFactoryPage.tsx`](factory/snapFactoryPage.tsx.md)           | Registers the pages beside the factory view: the graph of the repository's plans, and the factory's analytics. |
| [`snapFactoryView.tsx`](factory/snapFactoryView.tsx.md)           | Registers the factory's views: the sidebar overview and the pages for plans, analytics and agent docs. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../../components/ui/snap-view.md)
- [`src/frontend/features/factory/panel/`](../factory/panel.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pressSessionInFront`](factory/snapFactoryView.tsx.md#interface-pressSessionInFront) | function | ×2 | ×2 | A press on the session in front, which belongs to the checkout `project`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:87-98` |
| [`factoryView`](factory/snapFactoryView.tsx.md#interface-factoryView) | constant | ×1 | ×2 |  | `src/frontend/features/pi/factory/snapFactoryView.tsx:42-54` |
| [`followPickedSession`](factory/snapFactoryView.tsx.md#interface-followPickedSession) | function | ×1 | ×1 | After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without… | `src/frontend/features/pi/factory/snapFactoryView.tsx:73-78` |

**`pressSessionInFront`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:87-98` · function · ×2 files · ×2 uses

```tsx
export function pressSessionInFront(project: string)
```

A press on the session in front, which belongs to the checkout `project`.

- A factory session's factory view opens, also over that of another project, or steps out as Escape does
- Any other session has no factory view: what covers its chat closes, and so does an open factory
- While its factory work is not known yet, an open factory view stays until it is

**`factoryView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:42-54` · constant · ×1 files · ×2 uses

```tsx
export const factoryView
```

**`followPickedSession`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:73-78` · function · ×1 files · ×1 uses

```tsx
export function followPickedSession(threadId: string | null, isSupervisor: boolean)
```

After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without factory work.
