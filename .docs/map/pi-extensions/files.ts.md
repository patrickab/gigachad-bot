# `pi-extensions/files.ts`

Pi extension adding `/files`: pick a file the agent changed in this session and open it.
Entry: Pi command `/files`

In terminal Pi the picked file opens in the user's editor. In other modes it sends a custom message naming the file, which gigachad's thread view turns into opening it in the tab's file panel.

Consumes:
- The session branch: successful `edit` and `write` tool calls give the list
- `$VISUAL`, then `$EDITOR`, then `nano` in the terminal

Provides:
- The list of changed files, most recently changed first
- A custom message `open-file` with the absolute path, stored in the session

Invariants:
- The message type `open-file` and its `path` detail must match what the frontend's thread view (features/pi/openFile.tsx) expects
- The message is sent with `display` set: the transcript mapping of harness-bridge makes no item of a custom message that Pi does not display

State:
- None: the list is derived from the branch each time, so it follows resume, fork and tree navigation

Facts:
- In a thread the message is a `custom/open-file` transcript item: the frontend opens the file only when the item arrives live, not when the thread is loaded
- The message is stored in the session and reaches the model's context, so its text states what the user opened
- Files changed by other means, such as shell commands, are not listed
- Files that no longer exist are left out

## Directory

- [`pi-extensions/`](../pi-extensions.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `pi-extensions/files.ts:64-87` |

<a id="interface-default"></a>

**`default`** · `pi-extensions/files.ts:64-87` · function · ×0 files · ×0 uses

```ts
export default function filesExtension(pi: ExtensionAPI): void
```
