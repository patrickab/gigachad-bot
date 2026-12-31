# `src/frontend/features/pi/factory/snapFactoryView.tsx`

Registers the factory's views: the sidebar overview and the pages for plans, analytics and agent docs.

Consumes:
- The snap view system (views that float or dock in the sidebar, side panel or a tab) and the factory page paths

Provides:
- The four view definitions others open; their contents load lazily in the browser

Facts:
- The path means per view: plan page an item path, analytics a thread id or empty, agent docs a repository, overview a decision to reveal or empty
- A plan page is keyed without its tab, so switching tabs keeps the page and what is typed in it

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadAnalytics.tsx`](ThreadAnalytics.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](factoryPaths.ts.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](../session-page/snapSessionLog.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../SessionInbox.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../session-page/Orchestrators.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/WaitingInChat.tsx`](../session-page/WaitingInChat.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryItemView`](#interface-factoryItemView) | constant | ×4 | ×6 | `path` is `itemPath`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:29-36` |
| [`pressSessionInFront`](#interface-pressSessionInFront) | function | ×2 | ×2 | A press on the session in front, which belongs to the checkout `project`: from its chat alone to the chat with its… | `src/frontend/features/pi/factory/snapFactoryView.tsx:87-94` |
| [`factoryView`](#interface-factoryView) | constant | ×1 | ×1 | `path` is a decision to show, "" for none. | `src/frontend/features/pi/factory/snapFactoryView.tsx:63-75` |
| [`showFactoryOfSession`](#interface-showFactoryOfSession) | function | ×1 | ×1 | Show the factory of the session in front, whichever project it was open for, without the pages opened for another… | `src/frontend/features/pi/factory/snapFactoryView.tsx:78-81` |
| [`factoryAnalyticsView`](#interface-factoryAnalyticsView) | constant | ×0 | ×0 | `path` is the thread whose waves can be picked, "" for none. | `src/frontend/features/pi/factory/snapFactoryView.tsx:39-46` |
| [`factoryDocsView`](#interface-factoryDocsView) | constant | ×0 | ×0 | What an agent loads of the map of the repository at `path`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:49-56` |

<a id="interface-factoryItemView"></a>

**`factoryItemView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:29-36` · constant · ×4 files · ×6 uses

```tsx
export const factoryItemView
```

`path` is `itemPath`.

<a id="interface-pressSessionInFront"></a>

**`pressSessionInFront`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:87-94` · function · ×2 files · ×2 uses

```tsx
export function pressSessionInFront(project: string)
```

A press on the session in front, which belongs to the checkout `project`: from its chat alone to
the chat with its factory, also over that of another project, and from there back to the chat alone as Escape does.

<a id="interface-factoryView"></a>

**`factoryView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:63-75` · constant · ×1 files · ×1 uses

```tsx
export const factoryView
```

`path` is a decision to show, "" for none.

<a id="interface-showFactoryOfSession"></a>

**`showFactoryOfSession`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:78-81` · function · ×1 files · ×1 uses

```tsx
export function showFactoryOfSession()
```

Show the factory of the session in front, whichever project it was open for, without the pages opened for another session.

<a id="interface-factoryAnalyticsView"></a>

**`factoryAnalyticsView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:39-46` · constant · ×0 files · ×0 uses

```tsx
export const factoryAnalyticsView
```

`path` is the thread whose waves can be picked, "" for none.

<a id="interface-factoryDocsView"></a>

**`factoryDocsView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:49-56` · constant · ×0 files · ×0 uses

```tsx
export const factoryDocsView
```

What an agent loads of the map of the repository at `path`.
