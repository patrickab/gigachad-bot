# `packages/memory-store/apps/repo-map-explorer/capabilities/default.json`

Lists which app commands the explorer desktop app's own page may call.

The app shows pages of a remote server in the same window, so what a page may call is granted explicitly. This grant is for the bundled page only; the server's pages get the zoom commands at runtime.

Consumes:
- The commands declared in the build step

Provides:
- Access to the address, reachability and zoom commands for the bundled page

Invariants:
- The address commands are granted here only, so a server's page can never read or change the stored address

## Directory

- [`packages/memory-store/apps/repo-map-explorer/capabilities/`](../capabilities.md)
