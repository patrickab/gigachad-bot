# `pi-extensions/files.ts`

Pi extension adding `/files`: pick a file the agent changed in this session and open it.
Entry: Pi command `/files`

In gigachad's Pi tab the picked file opens in the tab's file panel; in terminal Pi it opens in the user's editor.

Consumes:
- The session branch: successful `edit` and `write` tool calls give the list
- `$VISUAL`, then `$EDITOR`, then `nano` in the terminal

Provides:
- A custom message `open-file` with the absolute path, which the web frontend turns into opening the file

Invariants:
- The message type `open-file` and its `path` detail must match what the frontend's thread view expects

State:
- None: the list is derived from the branch each time, so it follows resume, fork and tree navigation

Facts:
- The message is stored in the session and reaches the model's context, so its text states what the user opened
- Files changed by other means, such as shell commands, are not listed
- Files that no longer exist are left out

## Directory

- [`pi-extensions/`](../pi-extensions.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `pi-extensions/files.ts:72-94` |

<a id="interface-default"></a>

**`default`** · `pi-extensions/files.ts:72-94` · function · ×0 files · ×0 uses

```ts
export default function filesExtension(pi: ExtensionAPI): void
```
