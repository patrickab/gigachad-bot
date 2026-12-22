# `packages/harness-bridge/src/pi/agentDir.ts`

Builds the Pi agent dir of one session with a setup, from scratch at every start of its Pi process.

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/definition.ts`](definition.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/definition.ts`](definition.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BUILT_AGENT_DIR_NAMES`](#interface-BUILT_AGENT_DIR_NAMES) | constant | ×1 | ×1 | Top-level names this build places itself: no `agentDirEntries` entry or `agentDirFiles` path may lie at or under one. | `packages/harness-bridge/src/pi/agentDir.ts:31-36` |
| [`buildSessionAgentDir`](#interface-buildSessionAgentDir) | function | ×1 | ×1 | Rebuilds `directory` as the Pi agent dir of a session started with `definition`. | `packages/harness-bridge/src/pi/agentDir.ts:39-55` |

<a id="interface-BUILT_AGENT_DIR_NAMES"></a>

**`BUILT_AGENT_DIR_NAMES`** · `packages/harness-bridge/src/pi/agentDir.ts:31-36` · constant · ×1 files · ×1 uses

```ts
export const BUILT_AGENT_DIR_NAMES: ReadonlySet<string>
```

Top-level names this build places itself: no `agentDirEntries` entry or `agentDirFiles` path may lie at or under one.

<a id="interface-buildSessionAgentDir"></a>

**`buildSessionAgentDir`** · `packages/harness-bridge/src/pi/agentDir.ts:39-55` · function · ×1 files · ×1 uses

```ts
export async function buildSessionAgentDir(
  directory: string,
  userAgentDir: string,
  definition: ResolvedPiDefinition,
): Promise<void>
```

Rebuilds `directory` as the Pi agent dir of a session started with `definition`.
