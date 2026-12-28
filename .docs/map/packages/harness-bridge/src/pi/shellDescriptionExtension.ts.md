# `packages/harness-bridge/src/pi/shellDescriptionExtension.ts`

Adds a short description input to the shell tool of engine sessions, so clients can title each command.

Consumes:
- Pi's built-in `bash` tool definition and the session's loaded shell settings

Provides:
- A `bash` tool whose extra `description` input clients show as the call's title; execution is Pi's own

Facts:
- Registered at session start, and not when another extension already replaced `bash`: Pi exits at startup when two extensions register one tool while loading
- It never switches `bash` on: only the session's tool selection does
- Loaded from a copy, so it may import packages but no file of this project
- An override of `bash` does not get the user's shell settings (`shellPath`, `shellCommandPrefix`), so each call asks Pi for the loaded ones, and expands a leading `~` itself since Pi hands it out unexpanded
- `description` is optional because a codemode script and older conversations call the tool without it

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/harness-bridge/src/pi/shellDescriptionExtension.ts:13-19` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/shellDescriptionExtension.ts:13-19` · function · ×0 files · ×0 uses

```ts
export default function shellDescriptionExtension(pi: ExtensionAPI): void
```
