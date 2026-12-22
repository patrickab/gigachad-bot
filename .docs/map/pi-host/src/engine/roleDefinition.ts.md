# `pi-host/src/engine/roleDefinition.ts`

Builds an agent definition from a role file: with fresh tool grants for a new thread, without them for an existing one.

Reads roles/<name>.role.md anew on every call (harness-bridge loadRole) and builds the harness-neutral AgentDefinition (system prompt, tools, MCP servers, skills, context files, harness extras). roleSession serves createSession and role importNative and issues one grant per server in the role's serverTools; roleSetup gives the same definition without grants, plus the tools listed per server, for the thread setup refresh.

Consumes:
- harness-bridge loadRole/Role and roles/<name>.role.md
- ToolServer.issue for serverTools.gigachad (roleSession only, grant not yet bound)
- FactoryGrants.issue for serverTools.factory (roleSession only, CLI call)
- user's Pi agent dir files (PI_CODING_AGENT_DIR else ~/.pi/agent) for agentDirCopies
- workspace AGENTS.md and role/workspace context file paths

Provides:
- roleSession(role, request, rolesDirectory, toolServer?, factoryGrants?) -> {input with agent, grants}
- roleSetup(role, {harness, workspace}, rolesDirectory, toolServer?) -> {agent, gigachadTools?, factoryTools?}
- expandedSkills, ROLES_DIRECTORY

Invariants:
- Output agent holds context file PATHS only; the translation to the fork's body reads and inlines them
- roleSession: grant MCP entries are appended after role mcpServers, gigachad's first, factory's second
- roleSession issues new grants on every call; roleSetup issues none and has no side effect
- A role naming a tool server other than the running one or `factory` fails invalid_input in both

Facts:
- The role of a thread survives only as the role field of its gigachad token in tool-server.json

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`pi-host/src/tools/host.ts`](../tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ROLES_DIRECTORY`](#interface-ROLES_DIRECTORY) | constant | ×2 | ×2 | The repository's `roles/` folder. | `pi-host/src/engine/roleDefinition.ts:37` |
| [`RoleSession`](#interface-RoleSession) | type | ×1 | ×1 | `createSession`'s input and the tool grants its agent definition holds. | `pi-host/src/engine/roleDefinition.ts:56` |
| [`roleSession`](#interface-roleSession) | function | ×1 | ×2 | `createSession`'s input (without `role`) for role `roleName`: `agent` added, the role's defaults without a harness, its… | `pi-host/src/engine/roleDefinition.ts:62-79` |
| [`roleSetup`](#interface-roleSetup) | function | ×1 | ×1 | The setup of role `roleName` for an existing thread on `harness` in `workspace`, its server names checked against… | `pi-host/src/engine/roleDefinition.ts:82-89` |
| [`RoleSetup`](#interface-RoleSetup) | type | ×0 | ×0 | A role's agent definition without its server grants (`mcpServers` holds the role's own only), and the tools the role… | `pi-host/src/engine/roleDefinition.ts:53` |
| [`expandedSkills`](#interface-expandedSkills) | function | ×0 | ×0 | The role's skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)… | `pi-host/src/engine/roleDefinition.ts:138-151` |

<a id="interface-ROLES_DIRECTORY"></a>

**`ROLES_DIRECTORY`** · `pi-host/src/engine/roleDefinition.ts:37` · constant · ×2 files · ×2 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

<a id="interface-RoleSession"></a>

**`RoleSession`** · `pi-host/src/engine/roleDefinition.ts:56` · type · ×1 files · ×1 uses

```ts
export type RoleSession
```

`createSession`'s input and the tool grants its agent definition holds.

<a id="interface-roleSession"></a>

**`roleSession`** · `pi-host/src/engine/roleDefinition.ts:62-79` · function · ×1 files · ×2 uses

```ts
export async function roleSession(
  roleName: unknown,
  request: Record<string, unknown>,
  rolesDirectory: string,
  toolServer?: ToolServer,
  factoryGrants: FactoryGrants = createFactoryGrants(),
): Promise<RoleSession>
```

`createSession`'s input (without `role`) for role `roleName`: `agent` added, the role's defaults without a harness,
its server tools from `toolServer` and `factoryGrants`.

<a id="interface-roleSetup"></a>

**`roleSetup`** · `pi-host/src/engine/roleDefinition.ts:82-89` · function · ×1 files · ×1 uses

```ts
export async function roleSetup(
  roleName: unknown,
  thread: { harness: HarnessId; workspace: string },
  rolesDirectory: string,
  toolServer?: ToolServer,
): Promise<RoleSetup>
```

The setup of role `roleName` for an existing thread on `harness` in `workspace`, its server names checked against `toolServer`.

<a id="interface-RoleSetup"></a>

**`RoleSetup`** · `pi-host/src/engine/roleDefinition.ts:53` · type · ×0 files · ×0 uses

```ts
export type RoleSetup
```

A role's agent definition without its server grants (`mcpServers` holds the role's own only), and the tools the role
lists on pi-host's tool server and on agent-factory's, undefined where it lists none.

<a id="interface-expandedSkills"></a>

**`expandedSkills`** · `pi-host/src/engine/roleDefinition.ts:138-151` · function · ×0 files · ×0 uses

```ts
export async function expandedSkills(skills: readonly { name: string; path: string }[]): Promise<{ name: string; path: string }[]>
```

The role's skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)
replaced by the skills in it: Pi reads such a folder, but Claude takes only folders holding a `SKILL.md`.
