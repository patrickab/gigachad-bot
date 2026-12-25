# `packages/memory-store/apps/repo-map-explorer/src`

The native program of the explorer desktop app: its window, its settings and the guard over which pages it shows.

The window starts on the app's bundled address page and then shows the map explorer of the repo-map server the user chose. That page comes from the network, so this program keeps only the app's page and the stored server's origin in the window, sends every other http(s) link to the system browser and checks which page calls its zoom commands. The server address, zoom and window placement are kept as plain text files in the app's data directory.

## Boundaries

- A page of the server may call the zoom commands only, and only while that server is the stored one
- The build needs the bundled page scripts in `dist/` first

## Parent

- [`packages/memory-store/apps/repo-map-explorer/`](../repo-map-explorer.md)

## Contents

| Name                        | Description |
| --------------------------- | --- |
| [`main.rs`](src/main.rs.md) | The explorer desktop app itself: opens its one window, guards which pages it shows and keeps its settings. |

## Entry points

- [`packages/memory-store/apps/repo-map-explorer/src/main.rs`](src/main.rs.md) — The repo-map explorer desktop app
