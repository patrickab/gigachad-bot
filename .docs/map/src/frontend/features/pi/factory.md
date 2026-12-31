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

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`FactoryOverview.tsx`](factory/FactoryOverview.tsx.md) | The sidebar's factory overview for the thread in front: its repository's plans and links to factory pages. |
| [`ThreadAnalytics.tsx`](factory/ThreadAnalytics.tsx.md) | Gives the factory's analytics page the waves of one thread to pick from. |
| [`ThreadItemPage.tsx`](factory/ThreadItemPage.tsx.md)   | Shows a plan's page or the graph of all plans on behalf of a thread, whose session makes the changes. |
| [`factoryPaths.ts`](factory/factoryPaths.ts.md)         | Encodes and reads the path of a factory page: which entry, of which repository, changed from which thread. |
| [`snapFactoryView.tsx`](factory/snapFactoryView.tsx.md) | Registers the factory's views: the sidebar overview and the pages for plans, analytics and agent docs. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../../components/ui/snap-view.md)
- [`src/frontend/features/factory/panel/`](../factory/panel.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/session-page/`](session-page.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/session-page/`](session-page.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryItemView`](factory/snapFactoryView.tsx.md#interface-factoryItemView) | constant | ×2 | ×2 | `path` is `itemPath`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:30-37` |
| [`itemPath`](factory/factoryPaths.ts.md#interface-itemPath) | constant | ×2 | ×2 |  | `src/frontend/features/pi/factory/factoryPaths.ts:19-20` |
| [`pressSessionInFront`](factory/snapFactoryView.tsx.md#interface-pressSessionInFront) | function | ×2 | ×2 | A press on the session `threadId` in front, which belongs to the checkout `project`: from its overview or its chat… | `src/frontend/features/pi/factory/snapFactoryView.tsx:88-96` |
| [`factoryView`](factory/snapFactoryView.tsx.md#interface-factoryView) | constant | ×1 | ×1 | `path` is a decision to show, "" for none. | `src/frontend/features/pi/factory/snapFactoryView.tsx:64-76` |
| [`showFactoryOfSession`](factory/snapFactoryView.tsx.md#interface-showFactoryOfSession) | function | ×1 | ×1 | Show the factory of the session in front, whichever project it was open for, without the pages opened for another… | `src/frontend/features/pi/factory/snapFactoryView.tsx:79-82` |

**`factoryItemView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:30-37` · constant · ×2 files · ×2 uses

```tsx
export const factoryItemView
```

`path` is `itemPath`.

**`itemPath`** · `src/frontend/features/pi/factory/factoryPaths.ts:19-20` · constant · ×2 files · ×2 uses

```ts
export const itemPath
```

**`pressSessionInFront`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:88-96` · function · ×2 files · ×2 uses

```tsx
export function pressSessionInFront(threadId: string, project: string)
```

A press on the session `threadId` in front, which belongs to the checkout `project`: from its overview or its chat alone to
the chat with its factory, also over that of another project, and from there back to the chat alone as Escape does.

**`factoryView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:64-76` · constant · ×1 files · ×1 uses

```tsx
export const factoryView
```

`path` is a decision to show, "" for none.

**`showFactoryOfSession`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:79-82` · function · ×1 files · ×1 uses

```tsx
export function showFactoryOfSession()
```

Show the factory of the session in front, whichever project it was open for, without the pages opened for another session.
