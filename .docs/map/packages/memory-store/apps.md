# `packages/memory-store/apps`

Holds the desktop application of the memory-store package: a Linux window for browsing repository maps.

The explorer itself is a web page that a repo-map server delivers. The app adds the native window around it, a start page asking for the server's address, a zoom for the pages shown, and the guard over which pages that window may show.

## Parent

- [`packages/memory-store/`](../memory-store.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`repo-map-explorer/`](apps/repo-map-explorer.md) | Linux desktop app that shows the repository map explorer of a chosen server in a window of its own. |

## Imports from

- [`src/frontend/lib/`](../../src/frontend/lib.md)
