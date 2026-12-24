# `packages/memory-store/apps/repo-map-explorer/capabilities`

Permissions of the explorer desktop app: which app commands its own bundled page may call.

The app shows pages of a remote server in the same window as its own page, so every right to call the app is granted explicitly. Only the bundled page's grant is stored here; the chosen server's pages receive the zoom commands at runtime from the app itself.

## Boundaries

- The commands that read or change the stored server address are granted to the bundled page only, never to a server's page
- A command can be granted here only once the app's build step declares it

## Parent

- [`packages/memory-store/apps/repo-map-explorer/`](../repo-map-explorer.md)

## Contents

| Name                                           | Description |
| ---------------------------------------------- | --- |
| [`default.json`](capabilities/default.json.md) | Lists which app commands the explorer desktop app's own page may call. |
