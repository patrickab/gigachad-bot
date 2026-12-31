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
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryPage.tsx`](snapFactoryPage.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../SessionInbox.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/FactoryPage.tsx`](FactoryPage.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryItemView`](#interface-factoryItemView) | constant | ×3 | ×5 | `path` is `itemPath`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:39-46` |
| [`pressSessionInFront`](#interface-pressSessionInFront) | function | ×2 | ×2 | A press on the session in front, which belongs to the checkout `project`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:104-115` |
| [`factoryView`](#interface-factoryView) | constant | ×1 | ×1 | `path` is a decision to show, "" for none. | `src/frontend/features/pi/factory/snapFactoryView.tsx:59-71` |
| [`followPickedSession`](#interface-followPickedSession) | function | ×1 | ×1 | After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without… | `src/frontend/features/pi/factory/snapFactoryView.tsx:90-95` |

<a id="interface-factoryItemView"></a>

**`factoryItemView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:39-46` · constant · ×3 files · ×5 uses

```tsx
export const factoryItemView
```

`path` is `itemPath`.

<a id="interface-pressSessionInFront"></a>

**`pressSessionInFront`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:104-115` · function · ×2 files · ×2 uses

```tsx
export function pressSessionInFront(project: string)
```

A press on the session in front, which belongs to the checkout `project`.

- A factory session's factory view opens, also over that of another project, or steps out as Escape does
- Any other session has no factory view: what covers its chat closes, and so does an open factory
- While its factory work is not known yet, an open factory view stays until it is

<a id="interface-factoryView"></a>

**`factoryView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:59-71` · constant · ×1 files · ×1 uses

```tsx
export const factoryView
```

`path` is a decision to show, "" for none.

<a id="interface-followPickedSession"></a>

**`followPickedSession`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:90-95` · function · ×1 files · ×1 uses

```tsx
export function followPickedSession(threadId: string | null, isSupervisor: boolean)
```

After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without factory work.
