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
| [`AddConnector.tsx`](store/AddConnector.tsx.md)   | Lets the user install a connector, an MCP server, by typing its address in the store. |
| [`LibraryDetail.tsx`](store/LibraryDetail.tsx.md) | The store's detail view of an agent, skill or connector, with install, update and remove. |
| [`StoreDetail.tsx`](store/StoreDetail.tsx.md)     | Shared building blocks of the store's detail views, so all tabs look alike. |
| [`StoreTabView.tsx`](store/StoreTabView.tsx.md)   | One tab of the store window: a search row, the list of entries and the selected entry's details. |
| [`StoreWindow.tsx`](store/StoreWindow.tsx.md)     | The store's window: everything that can be browsed and installed, each kind in a tab. |
| [`defineStoreTab.ts`](store/defineStoreTab.ts.md) | Defines what a tab of the store window must provide: a searchable catalogue and a view of one entry. |
| [`libraryItems.ts`](store/libraryItems.ts.md)     | Keeps the details of agents, skills and connectors and runs their installs, updates and removals. |
| [`libraryTabs.tsx`](store/libraryTabs.tsx.md)     | Defines the store's Agents, Skills and Connectors tabs and their source filters. |
| [`piPackages.tsx`](store/piPackages.tsx.md)       | The store's tab of Pi packages from npm, showing commands to try and install them. |
| [`storeTabs.ts`](store/storeTabs.ts.md)           | Lists the tabs of the store window in the order shown. |
| [`useCatalogue.ts`](store/useCatalogue.ts.md)     | Loads the pages of a store tab's search and repeats them after something changed. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/sign-in/`](sign-in.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/features/settings/`](settings.md)
