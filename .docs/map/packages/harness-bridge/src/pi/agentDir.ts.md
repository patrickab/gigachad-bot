# `packages/harness-bridge/src/pi/agentDir.ts`

Builds a private Pi config directory per session, so Pi loads only what the session's agent definition allows.

A session's MCP servers reach Pi through `mcp.json` in its agent dir (the folder holding its login, models and settings), so a session that must load exactly its definition needs one of its own. The directory is rebuilt from scratch each time a session with an agent definition gets its Pi process launched. It shares the user's login, model catalogue, managed binaries and the listed entries through links and writes everything else fresh.

Consumes:
- An agent definition already validated by the resolver, which refuses entries and files at names this build places itself
- The user's Pi agent dir: login, model files, managed binaries, listed entries and selected settings keys

Provides:
- A session agent dir whose MCP config, readable by its owner only, holds exactly the definition's servers: their tools declared directly, those of an on-demand server left to Pi's tool search; a server with a `tools` list hides all others
- The list of reserved top-level names the definition check refuses

Invariants:
- Build only while no Pi process of the session runs: the directory is removed first
- Login and model files stay links, so a login Pi refreshes lands in the user's own files

Facts:
- A listed tool name containing `*` is dropped, because Pi reads it as a pattern that would expose more tools
- An empty `tools` list hides every tool of the server
- What a session writes into its agent dir outside linked entries is lost at the next start
- Pi expands `${VAR}` and runs `!command` in MCP env and header values; each `$` and `!` is prefixed with `$` to stay literal
- Listed entries missing from the user's agent dir are skipped silently; an entry under another listed one gets no link of its own
- A user `settings.json` that is no JSON object fails the build, but only when the definition has a `settingsKeys` list, also an empty one
- Without a `settingsKeys` list the session gets no `settings.json` at all; an empty list gives one without keys

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/definition.ts`](definition.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/definition.ts`](definition.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BUILT_AGENT_DIR_NAMES`](#interface-BUILT_AGENT_DIR_NAMES) | constant | ×1 | ×1 | Top-level names this build places itself: no `agentDirEntries` entry or `agentDirFiles` path may lie at or under one. | `packages/harness-bridge/src/pi/agentDir.ts:37-42` |
| [`buildSessionAgentDir`](#interface-buildSessionAgentDir) | function | ×1 | ×1 | Rebuilds `directory` as the Pi agent dir of a session started with `definition`. | `packages/harness-bridge/src/pi/agentDir.ts:45-61` |

<a id="interface-BUILT_AGENT_DIR_NAMES"></a>

**`BUILT_AGENT_DIR_NAMES`** · `packages/harness-bridge/src/pi/agentDir.ts:37-42` · constant · ×1 files · ×1 uses

```ts
export const BUILT_AGENT_DIR_NAMES: ReadonlySet<string>
```

Top-level names this build places itself: no `agentDirEntries` entry or `agentDirFiles` path may lie at or under one.

<a id="interface-buildSessionAgentDir"></a>

**`buildSessionAgentDir`** · `packages/harness-bridge/src/pi/agentDir.ts:45-61` · function · ×1 files · ×1 uses

```ts
export async function buildSessionAgentDir(
  directory: string,
  userAgentDir: string,
  definition: ResolvedPiDefinition,
): Promise<void>
```

Rebuilds `directory` as the Pi agent dir of a session started with `definition`.
