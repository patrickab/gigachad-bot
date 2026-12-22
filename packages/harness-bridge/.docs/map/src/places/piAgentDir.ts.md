# `src/places/piAgentDir.ts`

The user's Pi agent dir (contract `places`): where Pi keeps its settings, extensions and prompts. Pure apart from…

## Directory

- [`src/places/`](../places.md)

## Imported by

- [`src/index.ts`](../index.ts.md)
- [`src/pi/index.ts`](../pi/index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piAgentDir`](#interface-piAgentDir) | function | ×1 | ×1 | `PI_CODING_AGENT_DIR` when set and non-empty, else `~/.pi/agent`. | `src/places/piAgentDir.ts:7-10` |

<a id="interface-piAgentDir"></a>

**`piAgentDir`** · `src/places/piAgentDir.ts:7-10` · function · ×1 files · ×1 uses

```ts
export function piAgentDir(env: Record<string, string | undefined> = process.env): string
```

`PI_CODING_AGENT_DIR` when set and non-empty, else `~/.pi/agent`.
