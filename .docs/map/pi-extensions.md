# `pi-extensions`

The repository's own Pi extensions, loaded into Pi threads by the roles that list them, or into terminal Pi.

Type-checked with pi-host's node_modules through their own tsconfig; they have no packages or tests of their own.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`README.md`](pi-extensions/README.md.md)                     | Guide to the repository's Pi extensions, mainly how to connect terminal Pi to gigachad's tool server. |
| [`files.ts`](pi-extensions/files.ts.md)                       | Pi extension adding `/files`: pick a file the agent changed in this session and open it. |
| [`tool-server-wake.ts`](pi-extensions/tool-server-wake.ts.md) | Pi extension that wakes terminal Pi when gigachad's tool server reports something, such as a finished process. |
| [`tsconfig.json`](pi-extensions/tsconfig.json.md)             | TypeScript settings for checking the Pi extensions, based on those of genai-host. |

## Entry points

- [`pi-extensions/files.ts`](pi-extensions/files.ts.md) — Pi command `/files`
- [`pi-extensions/tool-server-wake.ts`](pi-extensions/tool-server-wake.ts.md) — Pi extension, installed as a user extension of terminal Pi
