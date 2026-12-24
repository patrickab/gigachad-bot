# `packages/memory-store/apps/repo-map-explorer/page/main.ts`

Script of the explorer app's start page: asks for the server address, stores it and opens the explorer.

With an address already stored, it opens the explorer straight away. The app's menu item for changing the server returns to this page with `?change`, which shows the prompt instead.

Consumes:
- The app's Rust commands for storing the address and checking the server
- The address form of the page

Provides:
- The way from app start to the explorer page, or the prompt with the reason a server cannot be reached

Invariants:
- No server is contacted before an address is chosen

Facts:
- The page replaces itself, so going back in the explorer never returns to it
- The address is stored before the server is checked, so an unreachable one stays stored and is offered again
- The app's commands are called through Tauri's injected object, without its npm package; outside the app the page shows the prompt with an error

## Directory

- [`packages/memory-store/apps/repo-map-explorer/page/`](../page.md)

## Imports

- [`packages/memory-store/apps/repo-map-explorer/page/address.ts`](address.ts.md)
