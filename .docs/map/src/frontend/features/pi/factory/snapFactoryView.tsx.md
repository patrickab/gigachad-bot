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
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryPage.tsx`](snapFactoryPage.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../PiTab.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../SessionInbox.tsx.md)
- [`src/frontend/features/pi/factory/FactoryPage.tsx`](FactoryPage.tsx.md)
- [`src/frontend/features/pi/factory/openItem.ts`](openItem.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryView`](#interface-factoryView) | constant | ×2 | ×3 |  | `src/frontend/features/pi/factory/snapFactoryView.tsx:42-54` |
| [`pressSessionInFront`](#interface-pressSessionInFront) | function | ×2 | ×2 | A press on the session in front, which belongs to the checkout `project`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:87-98` |
| [`factoryItemView`](#interface-factoryItemView) | constant | ×1 | ×2 | `path` is `itemPath`. | `src/frontend/features/pi/factory/snapFactoryView.tsx:23-30` |
| [`followPickedSession`](#interface-followPickedSession) | function | ×1 | ×1 | After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without… | `src/frontend/features/pi/factory/snapFactoryView.tsx:73-78` |

<a id="interface-factoryView"></a>

**`factoryView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:42-54` · constant · ×2 files · ×3 uses

```tsx
export const factoryView
```

<a id="interface-pressSessionInFront"></a>

**`pressSessionInFront`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:87-98` · function · ×2 files · ×2 uses

```tsx
export function pressSessionInFront(project: string)
```

A press on the session in front, which belongs to the checkout `project`.

- A factory session's factory view opens, also over that of another project, or steps out as Escape does
- Any other session has no factory view: what covers its chat closes, and so does an open factory
- While its factory work is not known yet, an open factory view stays until it is

<a id="interface-factoryItemView"></a>

**`factoryItemView`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:23-30` · constant · ×1 files · ×2 uses

```tsx
export const factoryItemView
```

`path` is `itemPath`.

<a id="interface-followPickedSession"></a>

**`followPickedSession`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:73-78` · function · ×1 files · ×1 uses

```tsx
export function followPickedSession(threadId: string | null, isSupervisor: boolean)
```

After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without factory work.
