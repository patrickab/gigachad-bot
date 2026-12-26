# `packages/harness-bridge/src/places/piAgentDir.ts`

Finds the user's Pi agent folder, where Pi keeps its settings, extensions and prompts.

Consumes:
- The `PI_CODING_AGENT_DIR` environment variable

Provides:
- The configured folder, else `~/.pi/agent`; an empty variable counts as unset

Facts:
- A leading `~` or `~/` is expanded to the home directory, as Pi does; `~name` is returned as written
- Unlike Pi's own `getAgentDir`, a `file://` value is returned as written
- The folder's existence is not checked

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/places/expandHome.ts`](expandHome.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](../pi/index.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](piExtras.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piAgentDir`](#interface-piAgentDir) | function | ×2 | ×3 | `PI_CODING_AGENT_DIR` with a leading `~` expanded as Pi does when set and non-empty, else `~/.pi/agent`. | `packages/harness-bridge/src/places/piAgentDir.ts:9-12` |

<a id="interface-piAgentDir"></a>

**`piAgentDir`** · `packages/harness-bridge/src/places/piAgentDir.ts:9-12` · function · ×2 files · ×3 uses

```ts
export function piAgentDir(env: Record<string, string | undefined> = process.env): string
```

`PI_CODING_AGENT_DIR` with a leading `~` expanded as Pi does when set and non-empty, else `~/.pi/agent`.
