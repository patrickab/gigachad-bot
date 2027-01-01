# `packages/harness-bridge/src/pi/shellDescriptionExtension.ts`

Replaces the shell tool of engine sessions: commands get a title input and can be kept from seeing secret variables.

Clients title each command with the model's few words on it. A session whose launch withholds secrets also needs its shell commands to run without those environment variables while the Pi process keeps them for models and extensions; this override of Pi's `bash` does that.

Consumes:
- Pi's built-in `bash` tool definition and the session's loaded shell settings
- The list of withheld variable names that the session's launch puts into the Pi process's environment

Provides:
- A `bash` tool whose extra `description` input clients show as the call's title; execution is Pi's own
- Where the launch names variables as withheld, commands run without them and without the list itself
- The name of the environment variable that carries the list

Invariants:
- Loaded from a copy, so it may import packages but no file of this project
- Pi's package is imported only on first use at run time, since the Pi service imports this file for its constant

Facts:
- Registered at session start, and not when another extension already replaced `bash`: Pi exits at startup when two extensions register one tool while loading. Such a replacement also gets no withholding
- This is no sandbox: a command can still read secret files or the environment of the Pi process
- It never switches `bash` on: only the session's tool selection does
- An override of `bash` does not get the user's shell settings (`shellPath`, `shellCommandPrefix`), so each call asks Pi for the loaded ones, and expands a leading `~` itself since Pi hands it out unexpanded
- `description` is optional because a codemode script and older conversations call the tool without it

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WITHHELD_NAMES_VARIABLE`](#interface-WITHHELD_NAMES_VARIABLE) | constant | ×1 | ×2 | Names, as a JSON list, the variables of the Pi process that the session's shell commands must not find. | `packages/harness-bridge/src/pi/shellDescriptionExtension.ts:10` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/harness-bridge/src/pi/shellDescriptionExtension.ts:16-25` |

<a id="interface-WITHHELD_NAMES_VARIABLE"></a>

**`WITHHELD_NAMES_VARIABLE`** · `packages/harness-bridge/src/pi/shellDescriptionExtension.ts:10` · constant · ×1 files · ×2 uses

```ts
export const WITHHELD_NAMES_VARIABLE
```

Names, as a JSON list, the variables of the Pi process that the session's shell commands must not find.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/shellDescriptionExtension.ts:16-25` · function · ×0 files · ×0 uses

```ts
export default function shellDescriptionExtension(pi: ExtensionAPI): void
```
