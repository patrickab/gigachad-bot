# `pi-extensions`

Add-ons for Pi, the coding agent program: open files an agent changed, and wake terminal Pi on tool events.

Pi runs both in the app's agent threads and on its own in a terminal. In the app, a picked file opens in the file panel of the agent's tab; in a terminal, it opens in the user's editor. Terminal Pi can also use gigachad's tool server, and the wake add-on starts a new turn there when a background process ends or another agent sends a message; without the server's token it follows nothing. The folder has no packages of its own: it is type-checked with genai-host's settings and dependencies.

## Where to change

- Connect terminal Pi to gigachad's tool server: `pi-extensions/README.md`, `pi-extensions/tool-server-wake.ts`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`README.md`](pi-extensions/README.md.md)                     | Guide to the repository's Pi extensions, mainly how to connect terminal Pi to gigachad's tool server. |
| [`files.ts`](pi-extensions/files.ts.md)                       | Pi extension adding `/files`: pick a file the agent changed in this session and open it. |
| [`tool-server-wake.ts`](pi-extensions/tool-server-wake.ts.md) | Pi extension that brings terminal Pi what gigachad's tool server has for it: process news and other agents' messages. |
| [`tsconfig.json`](pi-extensions/tsconfig.json.md)             | TypeScript settings for checking the Pi extensions, based on those of genai-host. |

## Entry points

- [`pi-extensions/files.ts`](pi-extensions/files.ts.md) — Pi command `/files`
- [`pi-extensions/tool-server-wake.ts`](pi-extensions/tool-server-wake.ts.md) — Pi extension, installed as a user extension of terminal Pi

## Imports from

- [`deploy/`](deploy.md)
