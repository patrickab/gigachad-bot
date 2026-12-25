# `pi-extensions`

Add-ons for Pi, the coding agent program: open files an agent changed, and wake terminal Pi on tool events.

Pi runs both in the app's agent threads and on its own in a terminal; these add-ons mainly serve the terminal. There, a file picked from those the agent changed opens in the user's editor. Outside a terminal the add-on only leaves a message naming the file, which the app's agent threads do not pass on to the frontend, so no file opens there.

Terminal Pi can also use gigachad's tool server, which gives agents tools such as a browser and background processes. The wake add-on follows that server's events and starts a new turn when a background process ends or another agent sends a message; without the server's token it follows nothing. The folder has no packages of its own: it is type-checked with genai-host's settings and the workspace's installed dependencies.

## Where to change

- Connect terminal Pi to gigachad's tool server: `pi-extensions/README.md`, `pi-extensions/tool-server-wake.ts`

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

## Imports from

- [`deploy/`](deploy.md)
