# `src/frontend/features/store`

The store: one window for browsing and installing agents, skills, connectors and Pi packages, each kind in its own tab.

Connectors are MCP servers that agents can use; Pi packages are extensions for the Pi coding agent, for which the store only shows the commands to run. The window owns look and behaviour (search, sorting, filter, paging, selection, loading and error states), and a tab only says what there is and how one entry looks in detail, so all kinds of things look and work alike. The settings menu opens it for users with host access, through the settings' on-demand loader, which loads the list of tabs together with the window.

`StoreWindow.tsx` shows one `StoreTabView.tsx` per visited tab and keeps it mounted until the window closes, which keeps the tab's text, sorting and selection. The view hands the settled search text and filter to `useCatalogue.ts`, which asks the tab's `search`, holds the loaded pages and drops answers that a newer search overtook. After an entry's detail reports a change, the same pages are loaded again and swapped in together; a failed load leaves the entries loaded before it in place, with the error above them. Agents, skills and connectors share `libraryTabs.tsx` and `LibraryDetail.tsx`; `libraryItems.ts` keeps their details and running installs outside the views, so an entry opened again still shows its install, and after each success it renews the agents the message box offers.

## Boundaries

- Start-page code never imports the window or the list of tabs statically: lint refuses it
- Of the other features, only the settings may import from here
- Of the other features, only the sign-in may be imported here: the store has no sign-in of its own

## Where to change

- Add a tab for another kind of thing to install: `src/frontend/features/store/defineStoreTab.ts`, `src/frontend/features/store/piPackages.tsx`, `src/frontend/features/store/storeTabs.ts`
- Give a new source of agents, skills or connectors a filter of its own: `src/frontend/features/store/libraryTabs.tsx`
- Change the header or sections every tab's detail shares: `src/frontend/features/store/StoreDetail.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`AddConnector.tsx`](store/AddConnector.tsx.md)   | The Connectors tab's control beside the search field: installs an MCP server by its address. |
| [`LibraryDetail.tsx`](store/LibraryDetail.tsx.md) | The right side of the store for an agent, a skill or a connector: what it is and brings, and installing, updating and… |
| [`StoreDetail.tsx`](store/StoreDetail.tsx.md)     | Shared parts of a store tab's `Detail`, so all tabs look alike: the entry's header, the titled parts below it, and what… |
| [`StoreTabView.tsx`](store/StoreTabView.tsx.md)   | One tab of the store window: search row, list of entries and the selected entry's `Detail`. |
| [`StoreWindow.tsx`](store/StoreWindow.tsx.md)     | The store: one window for everything that can be browsed and installed, each kind in a tab (contract store-window). |
| [`defineStoreTab.ts`](store/defineStoreTab.ts.md) | What a tab of the store window has to provide (contract store-window): a catalogue to search and a view of one entry. |
| [`libraryItems.ts`](store/libraryItems.ts.md)     | The items of the tabs Agents, Skills and Connectors beyond one view: their details, and the installs, updates and… |
| [`libraryTabs.tsx`](store/libraryTabs.tsx.md)     | The store's tabs Agents, Skills and Connectors, all made from one part over `/api/library` and told apart by data. |
| [`piPackages.tsx`](store/piPackages.tsx.md)       | The store's tab of Pi packages: npm packages with the `pi-package` keyword (what pi.dev/packages lists), with the… |
| [`storeTabs.ts`](store/storeTabs.ts.md)           | The tabs of the store window, in the order shown: a new kind of thing to install is one entry here. Loads with the… |
| [`useCatalogue.ts`](store/useCatalogue.ts.md)     | The loaded pages of one store tab's search: first page, loading more, and repeating the search after something changed. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/sign-in/`](sign-in.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)

## Imported by

- [`src/frontend/features/settings/`](settings.md)
