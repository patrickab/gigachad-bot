# `src/pi/agentDir.ts`

Rebuilds a session's own Pi agent dir (mcp.json, links to user files, optional settings.json) at every Pi start.

Needed because Pi reads MCP servers only from <agent dir>/mcp.json and settings from its agent dir. The dir lies in stateDir; auth.json, models.json, models-store.json are symlinks to the user's so refreshed logins stay the user's, and the user's `bin` (Pi's downloaded fd and rg) is linked when it exists; the directory is removed first, so a session's own writes into it are lost at the next start. The user's agent dir is created when missing, because Pi creates a missing linked file through its link but not a missing directory.

Consumes:
- ResolvedPiDefinition (definition.ts)
- the user's agent dir

Provides:
- buildSessionAgentDir, BUILT_AGENT_DIR_NAMES

Invariants:
- Build only while no Pi process of the session runs
- `$` and `!` in MCP env/header values are escaped so Pi does not expand or execute them
- `bin` is a built name: no agentDirEntries entry or agentDirFiles path may lie at or under it
- The user's agent dir exists after a build, so a first login write through the auth.json link can succeed

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/pi/definition.ts`](definition.ts.md)

## Imported by

- [`src/pi/definition.ts`](definition.ts.md)
- [`src/pi/launch.ts`](launch.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BUILT_AGENT_DIR_NAMES`](#interface-BUILT_AGENT_DIR_NAMES) | constant | ×1 | ×1 | Top-level names this build places itself: no `agentDirEntries` entry or `agentDirFiles` path may lie at or under one. | `src/pi/agentDir.ts:31-36` |
| [`buildSessionAgentDir`](#interface-buildSessionAgentDir) | function | ×1 | ×1 | Rebuilds `directory` as the Pi agent dir of a session started with `definition`. | `src/pi/agentDir.ts:39-55` |

<a id="interface-BUILT_AGENT_DIR_NAMES"></a>

**`BUILT_AGENT_DIR_NAMES`** · `src/pi/agentDir.ts:31-36` · constant · ×1 files · ×1 uses

```ts
export const BUILT_AGENT_DIR_NAMES: ReadonlySet<string>
```

Top-level names this build places itself: no `agentDirEntries` entry or `agentDirFiles` path may lie at or under one.

<a id="interface-buildSessionAgentDir"></a>

**`buildSessionAgentDir`** · `src/pi/agentDir.ts:39-55` · function · ×1 files · ×1 uses

```ts
export async function buildSessionAgentDir(
  directory: string,
  userAgentDir: string,
  definition: ResolvedPiDefinition,
): Promise<void>
```

Rebuilds `directory` as the Pi agent dir of a session started with `definition`.
