# `packages/agent-factory/src/base/settings.ts`

Defines the factory's settings and resolves them: per repository, per task, and per machine for its agents.

It answers how many rounds a task gets, which model each role runs on, and which extensions and prompts an agent is launched with. Repository settings come from the committed `factory.yaml`, which the parser of that file reads and checks against the table here; agent configuration comes from a file of the machine. Both lie over the shipped defaults.

Consumes:
- `defaults.yaml` of the package, which must name every tier, every role and all shipped agent keys
- `<factory home>/agents.yaml`, the machine's agent configuration

Provides:
- One table of settings with schema, default and the scopes each may be given in
- The strict check of a repository's `settings` section
- The paths of the keys of a `settings` section that are no repository settings, which the `factory.yaml` reader sets aside in an older release
- Resolution of a role to its tier and model
- The configured Pi extensions of an agent thread, checked to exist before a launch except for a `builtin:` one

Invariants:
- No runtime import cycle passes through this module, so it imports neither the `factory.yaml` parser nor the locks
- Among layers the last one wins; models and roles merge per name, every other setting is replaced
- A key set in `agents.yaml` replaces the shipped value whole, it is not merged

State:
- Shipped model defaults are cached per process; the agent configuration is read on every call

Facts:
- An `npm:` extension is passed as its installed folder, since Pi would otherwise install it again at every start; one not installed fails the launch
- A key of `agents.yaml` that is no agent key fails the read with the file and the key named
- The `mini` tier cannot be given to a role or a wave's task, only to a lone task or a supervisor's scout
- The default tier of a coder is the last one in its list

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](../agents/thread-agent.ts.md)
- [`packages/agent-factory/src/base/config.ts`](config.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](engine.ts.md)
- [`packages/agent-factory/src/base/models.ts`](models.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-test-kit.ts`](../plan/plan-test-kit.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/workspace/config-form.ts`](../workspace/config-form.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveSettings`](#interface-resolveSettings) | function | ×13 | ×15 | Each key: the last layer that sets it, else the table's default. `models` and `roles` merge per name over… | `packages/agent-factory/src/base/settings.ts:237-248` |
| [`roleTier`](#interface-roleTier) | function | ×8 | ×8 | The tier `role` runs on. `tier`: a task's `model`, one of `roles.coder` (refused otherwise), absent its last. | `packages/agent-factory/src/base/settings.ts:252-258` |
| [`agentConfig`](#interface-agentConfig) | function | ×4 | ×4 | The shipped `agents` with each key the machine file sets replaced; `~/` expanded in every path. | `packages/agent-factory/src/base/settings.ts:145-151` |
| [`loadDefaults`](#interface-loadDefaults) | function | ×3 | ×3 | The factory's default tiers and roles: every tier and role named. | `packages/agent-factory/src/base/settings.ts:100-110` |
| [`WAVE_TIERS`](#interface-WAVE_TIERS) | constant | ×2 | ×2 | The tiers a role and a wave's task may run on: mini serves only supervisor scouts and `tasks.start` tasks, cheap no… | `packages/agent-factory/src/base/settings.ts:24` |
| [`agentConfigPath`](#interface-agentConfigPath) | function | ×2 | ×3 |  | `packages/agent-factory/src/base/settings.ts:140-142` |
| [`roleModel`](#interface-roleModel) | function | ×2 | ×3 | The model `role` runs on: the model of its `roleTier`. | `packages/agent-factory/src/base/settings.ts:261-263` |
| [`settingsSchema`](#interface-settingsSchema) | function | ×2 | ×2 | The settings `scope` takes, each optional, no other key: an action's param and the check of committed settings. | `packages/agent-factory/src/base/settings.ts:81-83` |
| [`taskCoderTier`](#interface-taskCoderTier) | function | ×2 | ×2 | DECISION GATE: Coder tier of a `tasks.start` task: factory, the supervisor's tier when its role's TASK_TIERS has it,… | `packages/agent-factory/src/base/settings.ts:272-277` |
| [`MODEL_ID_PATTERN`](#interface-MODEL_ID_PATTERN) | constant | ×1 | ×1 | A `provider/model` id, as a schema pattern; `models.ts` checks the models list with the same pattern. | `packages/agent-factory/src/base/settings.ts:30` |
| [`SETTINGS`](#interface-SETTINGS) | constant | ×1 | ×1 | Every setting, once: its schema, its default (none: resolved elsewhere), the scopes that take it, its fields in the… | `packages/agent-factory/src/base/settings.ts:38-74` |
| [`TASK_TIERS`](#interface-TASK_TIERS) | constant | ×1 | ×1 | The tiers a `tasks.start` task may name, by its role. | `packages/agent-factory/src/base/settings.ts:26` |
| [`checkSettings`](#interface-checkSettings) | function | ×1 | ×2 | `raw` as repo settings, nothing being `{}`; an unknown key or a value outside its schema is `invalid`, named after… | `packages/agent-factory/src/base/settings.ts:89-92` |
| [`coderModels`](#interface-coderModels) | function | ×1 | ×2 | The coder models of a wave's `specs`, by task; a task's tier the coder has not is refused. | `packages/agent-factory/src/base/settings.ts:267-269` |
| [`factoryExtensions`](#interface-factoryExtensions) | function | ×1 | ×1 | Pi's `-e` sources of every agent's Pi: the configured extensions in load order, an `npm:` one as its installed… | `packages/agent-factory/src/base/settings.ts:219-221` |
| [`unknownSettingPaths`](#interface-unknownSettingPaths) | constant | ×1 | ×1 | The paths of the keys of `raw` that are no repo settings. | `packages/agent-factory/src/base/settings.ts:95` |
| [`AgentConfig`](#interface-AgentConfig) | interface | ×0 | ×0 | - `extensions`: pi `-e` sources: "npm:&lt;package>", "builtin:&lt;name>" or a path | `packages/agent-factory/src/base/settings.ts:122-129` |
| [`DEFAULTS_PATH`](#interface-DEFAULTS_PATH) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/settings.ts:97` |
| [`EngineConfig`](#interface-EngineConfig) | type | ×0 | ×0 | `connectPi`'s options; an absent one takes its default (`~/.pi/agent`, the engine service gigachad's genai-host uses). | `packages/agent-factory/src/base/settings.ts:132` |
| [`MAX_ROUNDS_LIMIT`](#interface-MAX_ROUNDS_LIMIT) | constant | ×0 | ×0 | DECISION GATE: Rounds limit: user settings `maxRounds` (default 2, at most MAX_ROUNDS_LIMIT) | `packages/agent-factory/src/base/settings.ts:22` |
| [`Scope`](#interface-Scope) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/settings.ts:28` |

<a id="interface-resolveSettings"></a>

**`resolveSettings`** · `packages/agent-factory/src/base/settings.ts:237-248` · function · ×13 files · ×15 uses

```ts
export function resolveSettings(layers: readonly StoredSettings[]): ResolvedSettings
```

Each key: the last layer that sets it, else the table's default. `models` and `roles`
merge per name over `defaults.yaml`.

<a id="interface-roleTier"></a>

**`roleTier`** · `packages/agent-factory/src/base/settings.ts:252-258` · function · ×8 files · ×8 uses

```ts
export function roleTier(settings: ModelSettings, role: ModelRole, tier?: Tier): Tier
```

The tier `role` runs on. `tier`: a task's `model`, one of `roles.coder` (refused otherwise), absent its last.

<a id="interface-agentConfig"></a>

**`agentConfig`** · `packages/agent-factory/src/base/settings.ts:145-151` · function · ×4 files · ×4 uses

```ts
export function agentConfig(): AgentConfig
```

The shipped `agents` with each key the machine file sets replaced; `~/` expanded in every path.

<a id="interface-loadDefaults"></a>

**`loadDefaults`** · `packages/agent-factory/src/base/settings.ts:100-110` · function · ×3 files · ×3 uses

```ts
export function loadDefaults(): ModelSettings
```

The factory's default tiers and roles: every tier and role named.

<a id="interface-WAVE_TIERS"></a>

**`WAVE_TIERS`** · `packages/agent-factory/src/base/settings.ts:24` · constant · ×2 files · ×2 uses

```ts
export const WAVE_TIERS: readonly Tier[]
```

The tiers a role and a wave's task may run on: mini serves only supervisor scouts and `tasks.start` tasks, cheap no agent.

<a id="interface-agentConfigPath"></a>

**`agentConfigPath`** · `packages/agent-factory/src/base/settings.ts:140-142` · function · ×2 files · ×3 uses

```ts
export function agentConfigPath(): string
```

<a id="interface-roleModel"></a>

**`roleModel`** · `packages/agent-factory/src/base/settings.ts:261-263` · function · ×2 files · ×3 uses

```ts
export function roleModel(settings: ModelSettings, role: ModelRole, tier?: Tier): string
```

The model `role` runs on: the model of its `roleTier`.

<a id="interface-settingsSchema"></a>

**`settingsSchema`** · `packages/agent-factory/src/base/settings.ts:81-83` · function · ×2 files · ×2 uses

```ts
export function settingsSchema(scope: Scope): Schema<StoredSettings>
```

The settings `scope` takes, each optional, no other key: an action's param and the check of committed settings.

<a id="interface-taskCoderTier"></a>

**`taskCoderTier`** · `packages/agent-factory/src/base/settings.ts:272-277` · function · ×2 files · ×2 uses

```ts
export function taskCoderTier(settings: ModelSettings, role: TaskRole, tier?: Tier): Tier
```

DECISION GATE: Coder tier of a `tasks.start` task: factory, the supervisor's tier when its role's TASK_TIERS has it, else the `coder` role's default

<a id="interface-MODEL_ID_PATTERN"></a>

**`MODEL_ID_PATTERN`** · `packages/agent-factory/src/base/settings.ts:30` · constant · ×1 files · ×1 uses

```ts
export const MODEL_ID_PATTERN
```

A `provider/model` id, as a schema pattern; `models.ts` checks the models list with the same pattern.

<a id="interface-SETTINGS"></a>

**`SETTINGS`** · `packages/agent-factory/src/base/settings.ts:38-74` · constant · ×1 files · ×1 uses

```ts
export const SETTINGS: Record<string, { schema: Schema; default?: unknown; scopes: Scope[]; form: FormFields }>
```

Every setting, once: its schema, its default (none: resolved elsewhere), the scopes that take it, its fields in the setup form.

<a id="interface-TASK_TIERS"></a>

**`TASK_TIERS`** · `packages/agent-factory/src/base/settings.ts:26` · constant · ×1 files · ×1 uses

```ts
export const TASK_TIERS: Record<TaskRole, readonly Tier[]>
```

The tiers a `tasks.start` task may name, by its role.

<a id="interface-checkSettings"></a>

**`checkSettings`** · `packages/agent-factory/src/base/settings.ts:89-92` · function · ×1 files · ×2 uses

```ts
export function checkSettings(raw: unknown, name = "settings"): StoredSettings
```

`raw` as repo settings, nothing being `{}`; an unknown key or a value outside its schema is `invalid`, named after `name`.

<a id="interface-coderModels"></a>

**`coderModels`** · `packages/agent-factory/src/base/settings.ts:267-269` · function · ×1 files · ×2 uses

```ts
export function coderModels(settings: ModelSettings, specs: readonly { key: string; model?: Tier }[]): Record<string, string>
```

The coder models of a wave's `specs`, by task; a task's tier the coder has not is refused.

<a id="interface-factoryExtensions"></a>

**`factoryExtensions`** · `packages/agent-factory/src/base/settings.ts:219-221` · function · ×1 files · ×1 uses

```ts
export function factoryExtensions(): string[]
```

Pi's `-e` sources of every agent's Pi: the configured extensions in load order, an `npm:` one as its installed directory.

<a id="interface-unknownSettingPaths"></a>

**`unknownSettingPaths`** · `packages/agent-factory/src/base/settings.ts:95` · constant · ×1 files · ×1 uses

```ts
export const unknownSettingPaths
```

The paths of the keys of `raw` that are no repo settings.

<a id="interface-AgentConfig"></a>

**`AgentConfig`** · `packages/agent-factory/src/base/settings.ts:122-129` · interface · ×0 files · ×0 uses

```ts
export interface AgentConfig
```

- `extensions`: pi `-e` sources: "npm:<package>", "builtin:<name>" or a path
- `readingTools`: loaded tools every role with an `otherTools` list sees beside it
- `hiddenTools`: tools no role sees
- `prompts`, `fastPrompts`: per role the fragment files leading its (fast-lane) system prompt
- `engine`: the machine's Pi engine (`base/engine.ts`): every agent's thread, the tool server, supervisor threads,
  transcripts; absent: the service already running at `connectPi`'s default place

<a id="interface-DEFAULTS_PATH"></a>

**`DEFAULTS_PATH`** · `packages/agent-factory/src/base/settings.ts:97` · constant · ×0 files · ×0 uses

```ts
export const DEFAULTS_PATH
```

<a id="interface-EngineConfig"></a>

**`EngineConfig`** · `packages/agent-factory/src/base/settings.ts:132` · type · ×0 files · ×0 uses

```ts
export type EngineConfig
```

`connectPi`'s options; an absent one takes its default (`~/.pi/agent`, the engine service gigachad's genai-host uses).

<a id="interface-MAX_ROUNDS_LIMIT"></a>

**`MAX_ROUNDS_LIMIT`** · `packages/agent-factory/src/base/settings.ts:22` · constant · ×0 files · ×0 uses

```ts
export const MAX_ROUNDS_LIMIT
```

DECISION GATE: Rounds limit: user settings `maxRounds` (default 2, at most MAX_ROUNDS_LIMIT)

<a id="interface-Scope"></a>

**`Scope`** · `packages/agent-factory/src/base/settings.ts:28` · type · ×0 files · ×0 uses

```ts
export type Scope
```
