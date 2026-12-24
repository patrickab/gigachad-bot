# `packages/memory-store/apps/repo-map-explorer/page`

?

## Parent

- [`packages/memory-store/apps/repo-map-explorer/`](../repo-map-explorer.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`address.ts`](page/address.ts.md) | Turns a server address as the user pasted it into the exact page address the explorer app opens. |
| [`index.html`](page/index.html.md) | The explorer desktop app's own page, where the user enters the address of the repo-map server. |
| [`main.ts`](page/main.ts.md)       | Script of the explorer app's start page: asks for the server address, stores it and opens the explorer. |
| [`shell.ts`](page/shell.ts.md)     | Script the explorer app runs in every page it shows, giving the window its zoom keys and Ctrl+wheel zoom. |
| [`zoom.ts`](page/zoom.ts.md)       | Decides which page zoom a key press or Ctrl+wheel step asks for in the explorer desktop app. |
