# `packages/memory-store/apps/repo-map-explorer`

Linux desktop app that shows the repository map explorer of a chosen server in a window of its own.

The explorer, a web page for browsing repository maps, is delivered by a repo-map server; this Tauri app (a Rust program around a web view) contains only the window, a page asking for the server's address and a zoom script for the pages it shows.

`mise run install` bundles the page and the zoom script into `dist/`, builds the Rust program that embeds them and installs the binary and an AppImage; running it again is the update. At start the bundled page takes the stored address or asks for one, checks that the server is reachable and then gives way to the server's explorer page. Because that page comes from the network, the native program keeps only its own page and the chosen server in the window and grants each app command separately. Address, zoom and window placement are stored as text files in the app's data directory.

## Boundaries

- Pages of the chosen server may call only the zoom commands; every other app command is reserved for the bundled page

## Where to change

- Add a command that a page can call in the app: `packages/memory-store/apps/repo-map-explorer/build.rs`, `packages/memory-store/apps/repo-map-explorer/capabilities`, `packages/memory-store/apps/repo-map-explorer/src`
- Raise the app's version: `packages/memory-store/apps/repo-map-explorer/Cargo.toml`, `packages/memory-store/apps/repo-map-explorer/tauri.conf.json`
- Change how the app is built, packaged or installed: `packages/memory-store/apps/repo-map-explorer/mise.toml`, `packages/memory-store/apps/repo-map-explorer/tauri.conf.json`

## Parent

- [`packages/memory-store/apps/`](../apps.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`capabilities/`](repo-map-explorer/capabilities.md)      | Permissions of the explorer desktop app: which app commands its own bundled page may call. |
| [`page/`](repo-map-explorer/page.md)                      | Web code bundled into the explorer desktop app: its server address page and the zoom script for every page. |
| [`src/`](repo-map-explorer/src.md)                        | The native program of the explorer desktop app: its window, its settings and the guard over which pages it shows. |
| [`.gitignore`](repo-map-explorer/.gitignore.md)           | Keeps the explorer desktop app's build output and generated files out of git. |
| [`Cargo.toml`](repo-map-explorer/Cargo.toml.md)           | Rust package manifest of the repo-map explorer, the Linux desktop app around the explorer page. |
| [`build.rs`](repo-map-explorer/build.rs.md)               | Build step of the explorer desktop app: embeds its configuration and declares the commands pages may call. |
| [`mise.toml`](repo-map-explorer/mise.toml.md)             | Toolchain versions and the build-and-install command of the explorer desktop app. |
| [`tauri.conf.json`](repo-map-explorer/tauri.conf.json.md) | Tauri configuration of the explorer desktop app: identity, page bundle, content security and packaging. |

## Imports from

- [`src/frontend/lib/`](../../../src/frontend/lib.md)
