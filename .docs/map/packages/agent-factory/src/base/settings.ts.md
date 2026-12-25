# `packages/agent-factory/src/base/settings.ts`

Defines the factory's settings and resolves them: per repository, per task, and per machine for its agents.

It answers how many rounds a task gets, which model each role runs on, and which extensions and prompts an agent is launched with. Repository settings come from the committed `factory.yaml`, agent configuration from a file of the machine, both over the shipped defaults. It also fixes where the factory keeps its files.

Consumes:
- `defaults.yaml` of the package, which must name every tier, every role and all shipped agent keys
- The `settings` section of `factory.yaml` at the tip of a repository's default branch
- `<factory home>/agents.yaml`, the machine's agent configuration
- harness-bridge for the default-branch rule and Pi's agent folder

Provides:
- One table of settings with schema, default and the scopes each may be given in
- Resolution of a role to its tier and model
- The list of extensions each Pi of a pi-slot host loads, checked to exist before a launch except for a `builtin:` one; agents run as engine threads do not load them
- The register of repositories the factory works for
- The factory root (package folder of one release) a new runner starts from: the current release's, for a wave's task the live wave runner's

Invariants:
- Working trees and other branches never supply settings, only the default branch's tip
- Among layers the last one wins; models and roles merge per name, every other setting is replaced
- A key set in `agents.yaml` replaces the shipped value whole, it is not merged
- The factory's own extension loads first, before any that swaps the edit tool

State:
- `<factory home>/repos/`: one empty file per registered repository, named by its URI-encoded path
- `<factory home>/releases/`: the link `current` names the release that runs, `previous` the one a rollback returns to
- Shipped model defaults are cached per process; the agent configuration is read on every call

Facts:
- An `npm:` extension is passed as its installed folder, since Pi would otherwise install it again at every start; one not installed fails the launch
- The `preview` setting is kept for clients and never acted on
- The `mini` tier cannot be given to a role or a wave's task, only to a lone task or a supervisor's scout
- The default tier of a coder is the last one in its list
- This module and the `factory.yaml` parser import each other, so neither may call the other while loading
- The waves folder and a wave's lock path are defined here because task code needs a live wave's release and may not import wave code
- A live wave's release is read from its runner's command line; it is stored nowhere

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](config.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](../agents/thread-agent.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/config.ts`](config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](engine.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](machine-sampler.ts.md)
- [`packages/agent-factory/src/base/models.ts`](models.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](release-call.ts.md)
- [`packages/agent-factory/src/base/release-users.ts`](release-users.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](run-facts.ts.md)
- [`packages/agent-factory/src/central/central-test-kit.ts`](../central/central-test-kit.ts.md)
- [`packages/agent-factory/src/central/proof.ts`](../central/proof.ts.md)
- [`packages/agent-factory/src/central/sync.ts`](../central/sync.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](../notify/notified.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](../pi/tool.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/core-sizes.ts`](../pool/core-sizes.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/stand-in-runners-test-kit.ts`](../wave/stand-in-runners-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryHome`](#interface-factoryHome) | function | ×37 | ×44 | The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of… | `packages/agent-factory/src/base/settings.ts:255-258` |
| [`resolveSettings`](#interface-resolveSettings) | function | ×12 | ×14 | Each key: the last layer that sets it, else the table's default. `models` and `roles` merge per name over… | `packages/agent-factory/src/base/settings.ts:375-386` |
| [`currentFactoryRoot`](#interface-currentFactoryRoot) | function | ×8 | ×11 | The factory root of the current release, also when its folder is gone (the start then fails naming it); without a… | `packages/agent-factory/src/base/settings.ts:277-282` |
| [`loadSettings`](#interface-loadSettings) | function | ×8 | ×8 | `committedSettings` without its source: what every reader of a repo's settings resolves over. | `packages/agent-factory/src/base/settings.ts:367-369` |
| [`ownFactoryRoot`](#interface-ownFactoryRoot) | constant | ×7 | ×11 | The factory root of the running code. | `packages/agent-factory/src/base/settings.ts:274` |
| [`roleTier`](#interface-roleTier) | function | ×7 | ×7 | The tier `role` runs on. `tier`: a task's `model`, one of `roles.coder` (refused otherwise), absent its last. | `packages/agent-factory/src/base/settings.ts:390-396` |
| [`releasesDir`](#interface-releasesDir) | function | ×5 | ×19 | The factory's releases (`src/release.ts`): its link `current` names the commit every runner and Pi's plugin run. | `packages/agent-factory/src/base/settings.ts:261-263` |
| [`repoDirName`](#interface-repoDirName) | function | ×5 | ×5 | Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it. | `packages/agent-factory/src/base/settings.ts:314-316` |
| [`waveLockPath`](#interface-waveLockPath) | function | ×5 | ×11 | The wave runner's lock: whoever holds it is the wave's one runner. | `packages/agent-factory/src/base/settings.ts:309-311` |
| [`agentConfig`](#interface-agentConfig) | function | ×4 | ×6 | The shipped `agents` with each key the machine file sets replaced; `~/` expanded in every path. | `packages/agent-factory/src/base/settings.ts:150-156` |
| [`registeredRepos`](#interface-registeredRepos) | function | ×4 | ×7 | The registered repositories, sorted. | `packages/agent-factory/src/base/settings.ts:333-338` |
| [`WAVE_TIERS`](#interface-WAVE_TIERS) | constant | ×3 | ×4 | The tiers a role and a wave's task may run on: mini serves only supervisor scouts and `tasks.start` tasks. | `packages/agent-factory/src/base/settings.ts:34` |
| [`factoryExtensions`](#interface-factoryExtensions) | function | ×3 | ×3 | Pi's `-e` sources of every factory pi in load order: the factory entry, then the configured extensions, an `npm:` one… | `packages/agent-factory/src/base/settings.ts:237-239` |
| [`registerRepo`](#interface-registerRepo) | function | ×3 | ×3 | Registers `repo` (a primary checkout): its registration file, empty. | `packages/agent-factory/src/base/settings.ts:328-330` |
| [`settingsSchema`](#interface-settingsSchema) | function | ×3 | ×3 | The settings `scope` takes, each optional, no other key: an action's param and the check of committed settings. | `packages/agent-factory/src/base/settings.ts:82-84` |
| [`wavesDir`](#interface-wavesDir) | function | ×3 | ×16 | What runs of every wave: the links to the waves' homes, their runners' logs and locks, their markers. | `packages/agent-factory/src/base/settings.ts:304-306` |
| [`agentConfigPath`](#interface-agentConfigPath) | function | ×2 | ×4 |  | `packages/agent-factory/src/base/settings.ts:145-147` |
| [`linkedCommit`](#interface-linkedCommit) | function | ×2 | ×6 | The commit the link `name` (`current`, `previous`) points at, null without one. | `packages/agent-factory/src/base/settings.ts:269-271` |
| [`roleModel`](#interface-roleModel) | function | ×2 | ×3 | The model `role` runs on: the model of its `roleTier`. | `packages/agent-factory/src/base/settings.ts:399-401` |
| [`taskCoderTier`](#interface-taskCoderTier) | function | ×2 | ×2 | DECISION GATE: Coder tier of a `tasks.start` task: factory, the supervisor's tier when its role's TASK_TIERS has it,… | `packages/agent-factory/src/base/settings.ts:410-415` |
| [`taskFactoryRoot`](#interface-taskFactoryRoot) | function | ×2 | ×3 | The factory root a runner of a task of `wave` starts from: the live wave runner's, else the current release's. | `packages/agent-factory/src/base/settings.ts:285-288` |
| [`threadHarness`](#interface-threadHarness) | function | ×2 | ×2 | The harness a thread of an agent on `tier` runs on: the configured one, else pi-bare. | `packages/agent-factory/src/base/settings.ts:159-161` |
| [`MODEL_ID_PATTERN`](#interface-MODEL_ID_PATTERN) | constant | ×1 | ×1 | A `provider/model` id, as a schema pattern; `models.ts` checks the models list with the same pattern. | `packages/agent-factory/src/base/settings.ts:40` |
| [`ModelSettings`](#interface-ModelSettings) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/settings.ts:74` |
| [`ResolvedSettings`](#interface-ResolvedSettings) | type | ×1 | ×2 |  | `packages/agent-factory/src/base/settings.ts:75` |
| [`TASK_TIERS`](#interface-TASK_TIERS) | constant | ×1 | ×1 | The tiers a `tasks.start` task may name, by its role. | `packages/agent-factory/src/base/settings.ts:36` |
| [`WAVE_RUNNER_ENTRY`](#interface-WAVE_RUNNER_ENTRY) | constant | ×1 | ×1 | The entry of a wave's runner below its factory root. | `packages/agent-factory/src/base/settings.ts:291` |
| [`checkSettings`](#interface-checkSettings) | function | ×1 | ×1 | `raw` as repo settings, nothing being `{}`; an unknown key or a value outside its schema is `invalid`, named after… | `packages/agent-factory/src/base/settings.ts:89-93` |
| [`coderModels`](#interface-coderModels) | function | ×1 | ×2 | The coder models of a wave's `specs`, by task; a task's tier the coder has not is refused. | `packages/agent-factory/src/base/settings.ts:405-407` |
| [`committedSettings`](#interface-committedSettings) | function | ×1 | ×1 | The `settings` section of `factory.yaml` at the tip of `repo`'s default branch; `{}` without a default branch, the file… | `packages/agent-factory/src/base/settings.ts:349-364` |
| [`linkTarget`](#interface-linkTarget) | constant | ×1 | ×3 | What the link `name` (`current`, `previous`) points at, relative to the releases folder: `&lt;commit>` or… | `packages/agent-factory/src/base/settings.ts:266` |
| [`loadDefaults`](#interface-loadDefaults) | function | ×1 | ×1 | The factory's default tiers and roles: every tier and role named. | `packages/agent-factory/src/base/settings.ts:98-108` |
| [`AgentConfig`](#interface-AgentConfig) | interface | ×0 | ×0 | - `extensions`: pi `-e` sources after the factory entry: "npm:&lt;package>", "builtin:&lt;name>" or a path | `packages/agent-factory/src/base/settings.ts:122-130` |
| [`CommittedSettings`](#interface-CommittedSettings) | type | ×0 | ×0 | A repo's stored settings and where they come from; `source` null: no `factory.yaml` on a default branch. | `packages/agent-factory/src/base/settings.ts:343` |
| [`DEFAULTS_PATH`](#interface-DEFAULTS_PATH) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/settings.ts:95` |
| [`EngineConfig`](#interface-EngineConfig) | type | ×0 | ×0 | `connectPi`'s options; an absent one takes its default (`~/.pi/agent`, the engine service gigachad's genai-host uses). | `packages/agent-factory/src/base/settings.ts:133` |
| [`MAX_ROUNDS_LIMIT`](#interface-MAX_ROUNDS_LIMIT) | constant | ×0 | ×0 | DECISION GATE: Rounds limit: user settings `maxRounds` (default 2, at most MAX_ROUNDS_LIMIT) | `packages/agent-factory/src/base/settings.ts:32` |
| [`SETTINGS`](#interface-SETTINGS) | constant | ×0 | ×0 | Every setting, once: its schema, its default (none: resolved elsewhere), the scopes that take it. | `packages/agent-factory/src/base/settings.ts:46-72` |
| [`Scope`](#interface-Scope) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/settings.ts:38` |

<a id="interface-factoryHome"></a>

**`factoryHome`** · `packages/agent-factory/src/base/settings.ts:255-258` · function · ×37 files · ×44 uses

```ts
export function factoryHome(): string
```

The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of
its own whose `factory` links to the user's, and below that long path a slot host's socket exceeds the unix limit.

<a id="interface-resolveSettings"></a>

**`resolveSettings`** · `packages/agent-factory/src/base/settings.ts:375-386` · function · ×12 files · ×14 uses

```ts
export function resolveSettings(layers: readonly StoredSettings[]): ResolvedSettings
```

Each key: the last layer that sets it, else the table's default. `models` and `roles`
merge per name over `defaults.yaml`.

<a id="interface-currentFactoryRoot"></a>

**`currentFactoryRoot`** · `packages/agent-factory/src/base/settings.ts:277-282` · function · ×8 files · ×11 uses

```ts
export async function currentFactoryRoot(): Promise<string>
```

The factory root of the current release, also when its folder is gone (the start then fails naming it); without a `current` link the running code's.

<a id="interface-loadSettings"></a>

**`loadSettings`** · `packages/agent-factory/src/base/settings.ts:367-369` · function · ×8 files · ×8 uses

```ts
export async function loadSettings(repo: string): Promise<StoredSettings>
```

`committedSettings` without its source: what every reader of a repo's settings resolves over.

<a id="interface-ownFactoryRoot"></a>

**`ownFactoryRoot`** · `packages/agent-factory/src/base/settings.ts:274` · constant · ×7 files · ×11 uses

```ts
export const ownFactoryRoot: string
```

The factory root of the running code.

<a id="interface-roleTier"></a>

**`roleTier`** · `packages/agent-factory/src/base/settings.ts:390-396` · function · ×7 files · ×7 uses

```ts
export function roleTier(settings: ModelSettings, role: ModelRole, tier?: Tier): Tier
```

The tier `role` runs on. `tier`: a task's `model`, one of `roles.coder` (refused otherwise), absent its last.

<a id="interface-releasesDir"></a>

**`releasesDir`** · `packages/agent-factory/src/base/settings.ts:261-263` · function · ×5 files · ×19 uses

```ts
export function releasesDir(): string
```

The factory's releases (`src/release.ts`): its link `current` names the commit every runner and Pi's plugin run.

<a id="interface-repoDirName"></a>

**`repoDirName`** · `packages/agent-factory/src/base/settings.ts:314-316` · function · ×5 files · ×5 uses

```ts
export function repoDirName(repo: string): string
```

Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it.

<a id="interface-waveLockPath"></a>

**`waveLockPath`** · `packages/agent-factory/src/base/settings.ts:309-311` · function · ×5 files · ×11 uses

```ts
export function waveLockPath(id: string): string
```

The wave runner's lock: whoever holds it is the wave's one runner.

<a id="interface-agentConfig"></a>

**`agentConfig`** · `packages/agent-factory/src/base/settings.ts:150-156` · function · ×4 files · ×6 uses

```ts
export function agentConfig(): AgentConfig
```

The shipped `agents` with each key the machine file sets replaced; `~/` expanded in every path.

<a id="interface-registeredRepos"></a>

**`registeredRepos`** · `packages/agent-factory/src/base/settings.ts:333-338` · function · ×4 files · ×7 uses

```ts
export async function registeredRepos(): Promise<string[]>
```

The registered repositories, sorted.

<a id="interface-WAVE_TIERS"></a>

**`WAVE_TIERS`** · `packages/agent-factory/src/base/settings.ts:34` · constant · ×3 files · ×4 uses

```ts
export const WAVE_TIERS: readonly Tier[]
```

The tiers a role and a wave's task may run on: mini serves only supervisor scouts and `tasks.start` tasks.

<a id="interface-factoryExtensions"></a>

**`factoryExtensions`** · `packages/agent-factory/src/base/settings.ts:237-239` · function · ×3 files · ×3 uses

```ts
export function factoryExtensions(): string[]
```

Pi's `-e` sources of every factory pi in load order: the factory entry, then the configured extensions, an `npm:` one as its installed directory.

<a id="interface-registerRepo"></a>

**`registerRepo`** · `packages/agent-factory/src/base/settings.ts:328-330` · function · ×3 files · ×3 uses

```ts
export async function registerRepo(repo: string): Promise<void>
```

Registers `repo` (a primary checkout): its registration file, empty.

<a id="interface-settingsSchema"></a>

**`settingsSchema`** · `packages/agent-factory/src/base/settings.ts:82-84` · function · ×3 files · ×3 uses

```ts
export function settingsSchema(scope: Scope): Schema<StoredSettings>
```

The settings `scope` takes, each optional, no other key: an action's param and the check of committed settings.

<a id="interface-wavesDir"></a>

**`wavesDir`** · `packages/agent-factory/src/base/settings.ts:304-306` · function · ×3 files · ×16 uses

```ts
export function wavesDir(): string
```

What runs of every wave: the links to the waves' homes, their runners' logs and locks, their markers.

<a id="interface-agentConfigPath"></a>

**`agentConfigPath`** · `packages/agent-factory/src/base/settings.ts:145-147` · function · ×2 files · ×4 uses

```ts
export function agentConfigPath(): string
```

<a id="interface-linkedCommit"></a>

**`linkedCommit`** · `packages/agent-factory/src/base/settings.ts:269-271` · function · ×2 files · ×6 uses

```ts
export async function linkedCommit(name: string): Promise<string | null>
```

The commit the link `name` (`current`, `previous`) points at, null without one.

<a id="interface-roleModel"></a>

**`roleModel`** · `packages/agent-factory/src/base/settings.ts:399-401` · function · ×2 files · ×3 uses

```ts
export function roleModel(settings: ModelSettings, role: ModelRole, tier?: Tier): string
```

The model `role` runs on: the model of its `roleTier`.

<a id="interface-taskCoderTier"></a>

**`taskCoderTier`** · `packages/agent-factory/src/base/settings.ts:410-415` · function · ×2 files · ×2 uses

```ts
export function taskCoderTier(settings: ModelSettings, role: TaskRole, tier?: Tier): Tier
```

DECISION GATE: Coder tier of a `tasks.start` task: factory, the supervisor's tier when its role's TASK_TIERS has it, else the `coder` role's default

<a id="interface-taskFactoryRoot"></a>

**`taskFactoryRoot`** · `packages/agent-factory/src/base/settings.ts:285-288` · function · ×2 files · ×3 uses

```ts
export async function taskFactoryRoot(wave: string | null): Promise<string>
```

The factory root a runner of a task of `wave` starts from: the live wave runner's, else the current release's.

<a id="interface-threadHarness"></a>

**`threadHarness`** · `packages/agent-factory/src/base/settings.ts:159-161` · function · ×2 files · ×2 uses

```ts
export function threadHarness(tier: Tier): string
```

The harness a thread of an agent on `tier` runs on: the configured one, else pi-bare.

<a id="interface-MODEL_ID_PATTERN"></a>

**`MODEL_ID_PATTERN`** · `packages/agent-factory/src/base/settings.ts:40` · constant · ×1 files · ×1 uses

```ts
export const MODEL_ID_PATTERN
```

A `provider/model` id, as a schema pattern; `models.ts` checks the models list with the same pattern.

<a id="interface-ModelSettings"></a>

**`ModelSettings`** · `packages/agent-factory/src/base/settings.ts:74` · type · ×1 files · ×1 uses

```ts
export type ModelSettings
```

<a id="interface-ResolvedSettings"></a>

**`ResolvedSettings`** · `packages/agent-factory/src/base/settings.ts:75` · type · ×1 files · ×2 uses

```ts
export type ResolvedSettings
```

<a id="interface-TASK_TIERS"></a>

**`TASK_TIERS`** · `packages/agent-factory/src/base/settings.ts:36` · constant · ×1 files · ×1 uses

```ts
export const TASK_TIERS: Record<TaskRole, readonly Tier[]>
```

The tiers a `tasks.start` task may name, by its role.

<a id="interface-WAVE_RUNNER_ENTRY"></a>

**`WAVE_RUNNER_ENTRY`** · `packages/agent-factory/src/base/settings.ts:291` · constant · ×1 files · ×1 uses

```ts
export const WAVE_RUNNER_ENTRY
```

The entry of a wave's runner below its factory root.

<a id="interface-checkSettings"></a>

**`checkSettings`** · `packages/agent-factory/src/base/settings.ts:89-93` · function · ×1 files · ×1 uses

```ts
export function checkSettings(raw: unknown, name = "settings"): StoredSettings
```

`raw` as repo settings, nothing being `{}`; an unknown key or a value outside its schema is `invalid`, named after `name`.

<a id="interface-coderModels"></a>

**`coderModels`** · `packages/agent-factory/src/base/settings.ts:405-407` · function · ×1 files · ×2 uses

```ts
export function coderModels(settings: ModelSettings, specs: readonly { key: string; model?: Tier }[]): Record<string, string>
```

The coder models of a wave's `specs`, by task; a task's tier the coder has not is refused.

<a id="interface-committedSettings"></a>

**`committedSettings`** · `packages/agent-factory/src/base/settings.ts:349-364` · function · ×1 files · ×1 uses

```ts
export async function committedSettings(repo: string): Promise<CommittedSettings>
```

The `settings` section of `factory.yaml` at the tip of `repo`'s default branch; `{}` without a default branch, the
file or the section. Throws `invalid` naming the key when the committed file is wrong.

<a id="interface-linkTarget"></a>

**`linkTarget`** · `packages/agent-factory/src/base/settings.ts:266` · constant · ×1 files · ×3 uses

```ts
export const linkTarget
```

What the link `name` (`current`, `previous`) points at, relative to the releases folder: `<commit>` or `<commit>/<package dir>`.

<a id="interface-loadDefaults"></a>

**`loadDefaults`** · `packages/agent-factory/src/base/settings.ts:98-108` · function · ×1 files · ×1 uses

```ts
export function loadDefaults(path = DEFAULTS_PATH): ModelSettings
```

The factory's default tiers and roles: every tier and role named.

<a id="interface-AgentConfig"></a>

**`AgentConfig`** · `packages/agent-factory/src/base/settings.ts:122-130` · interface · ×0 files · ×0 uses

```ts
export interface AgentConfig
```

- `extensions`: pi `-e` sources after the factory entry: "npm:<package>", "builtin:<name>" or a path
- `readingTools`: loaded tools every role with an `otherTools` list sees beside it
- `hiddenTools`: tools no role sees
- `prompts`, `fastPrompts`: per role the fragment files leading its (fast-lane) system prompt
- `engine`: the machine's Pi engine (`base/engine.ts`): tool server, supervisor threads, transcripts; `agents: true`
  also runs every agent as an engine thread, else agents run in pi-slot hosts
- `harnesses`: tier -> harness id of the threads the factory starts (`threadHarness`); absent: pi-bare, the only
  harness the Pi engine serves

<a id="interface-CommittedSettings"></a>

**`CommittedSettings`** · `packages/agent-factory/src/base/settings.ts:343` · type · ×0 files · ×0 uses

```ts
export type CommittedSettings
```

A repo's stored settings and where they come from; `source` null: no `factory.yaml` on a default branch.

<a id="interface-DEFAULTS_PATH"></a>

**`DEFAULTS_PATH`** · `packages/agent-factory/src/base/settings.ts:95` · constant · ×0 files · ×0 uses

```ts
export const DEFAULTS_PATH
```

<a id="interface-EngineConfig"></a>

**`EngineConfig`** · `packages/agent-factory/src/base/settings.ts:133` · type · ×0 files · ×0 uses

```ts
export type EngineConfig
```

`connectPi`'s options; an absent one takes its default (`~/.pi/agent`, the engine service gigachad's genai-host uses).

<a id="interface-MAX_ROUNDS_LIMIT"></a>

**`MAX_ROUNDS_LIMIT`** · `packages/agent-factory/src/base/settings.ts:32` · constant · ×0 files · ×0 uses

```ts
export const MAX_ROUNDS_LIMIT
```

DECISION GATE: Rounds limit: user settings `maxRounds` (default 2, at most MAX_ROUNDS_LIMIT)

<a id="interface-SETTINGS"></a>

**`SETTINGS`** · `packages/agent-factory/src/base/settings.ts:46-72` · constant · ×0 files · ×0 uses

```ts
export const SETTINGS: Record<string, { schema: Schema; default?: unknown; scopes: Scope[] }>
```

Every setting, once: its schema, its default (none: resolved elsewhere), the scopes that take it.

<a id="interface-Scope"></a>

**`Scope`** · `packages/agent-factory/src/base/settings.ts:38` · type · ×0 files · ×0 uses

```ts
export type Scope
```
