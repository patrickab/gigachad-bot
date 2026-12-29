# `packages/agent-factory/src/actions/action.ts`

Defines what a factory action is, plus the parameter schemas, helpers and help text all actions share

An action is one command of the factory, such as starting a task, called by the command line, other programs or agents. This file is the common form every action is declared in, so that its schema, help text, execution and the card shown to people stay in one place. It also renders the action list and the full help of one action.

Consumes:
- pi-schema property records: a parameter is required unless wrapped in opt()
- The git primary checkout lookup, to turn any path inside a repository into its main checkout
- The task body fields of the task domain, merged into the schema of a wave task

Provides:
- Parameter, result and view types inferred from one declaration, on which the action name and result types are built
- An action's help given as text or as a function that builds it each time it is read, not while the module loads
- One shared description for each parameter key that several actions offered to a role describe differently, used in the merged schema of the agents' tool
- A `repo` parameter resolved against the caller's directory: invalid when relative without one, not_found outside a git repository

Invariants:
- Run, view and cause reader are functions, so an action's JSON carries only its spec
- A shared parameter description must be true for every action that declares the key
- A key without a shared description shows the first action's own text in the merged schema, so a key described differently by two actions of a role needs one
- The spec keeps the key order summary, help, params, mutates, repair, which clients print

Facts:
- An action without a view is never offered to an agent and prints as JSON
- A repair action stays callable but is left out of the supervisor's tool
- Params are checked once before the run by the dispatcher; a run checks only what the schema cannot express

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](../agents/prompts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](../views/agent-view.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-decisions.ts`](actions-decisions.ts.md)
- [`packages/agent-factory/src/actions/actions-explainers.ts`](actions-explainers.ts.md)
- [`packages/agent-factory/src/actions/actions-figures.ts`](actions-figures.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-grants.ts`](actions-grants.ts.md)
- [`packages/agent-factory/src/actions/actions-graph.ts`](actions-graph.ts.md)
- [`packages/agent-factory/src/actions/actions-help.ts`](actions-help.ts.md)
- [`packages/agent-factory/src/actions/actions-insights.ts`](actions-insights.ts.md)
- [`packages/agent-factory/src/actions/actions-map.ts`](actions-map.ts.md)
- [`packages/agent-factory/src/actions/actions-notices.ts`](actions-notices.ts.md)
- [`packages/agent-factory/src/actions/actions-planner.ts`](actions-planner.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-release.ts`](actions-release.ts.md)
- [`packages/agent-factory/src/actions/actions-reviews.ts`](actions-reviews.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](actions-waves.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](actions-workspaces.ts.md)
- [`packages/agent-factory/src/actions/calling-agent.ts`](calling-agent.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](factory-tool.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/pi/defaults-command.ts`](../pi/defaults-command.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`action`](#interface-action) | function | ×22 | ×84 | An action; its JSON keeps the key order clients print: summary, help, params, mutates, repair. | `packages/agent-factory/src/actions/action.ts:83-97` |
| [`namespace`](#interface-namespace) | function | ×22 | ×22 | `declared` as it is, its action names and types inferred for `ActionName` and `ActionResult`. | `packages/agent-factory/src/actions/action.ts:109-111` |
| [`primaryOf`](#interface-primaryOf) | function | ×14 | ×32 | The primary checkout of the repository `repo` is in. | `packages/agent-factory/src/actions/action.ts:189-196` |
| [`REPO`](#interface-REPO) | constant | ×11 | ×26 |  | `packages/agent-factory/src/actions/action.ts:149` |
| [`ActionContext`](#interface-ActionContext) | interface | ×4 | ×6 | `cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the… | `packages/agent-factory/src/actions/action.ts:35-41` |
| [`AnyAction`](#interface-AnyAction) | type | ×3 | ×7 | An action as the core and the `factory` tool call it: params checked by the schema, result plain JSON. | `packages/agent-factory/src/actions/action.ts:67` |
| [`QUESTION_ID`](#interface-QUESTION_ID) | constant | ×2 | ×2 | The question a message answers, as the pools name it to its recipient. | `packages/agent-factory/src/actions/action.ts:154` |
| [`TAG`](#interface-TAG) | constant | ×2 | ×3 |  | `packages/agent-factory/src/actions/action.ts:174` |
| [`WAVE_ID`](#interface-WAVE_ID) | constant | ×2 | ×9 |  | `packages/agent-factory/src/actions/action.ts:151` |
| [`repoPath`](#interface-repoPath) | function | ×2 | ×2 | `repo` resolved against `cwd`; a relative one without `cwd` is `invalid`. | `packages/agent-factory/src/actions/action.ts:182-186` |
| [`tagParam`](#interface-tagParam) | function | ×2 | ×5 | A tag param, `invalid` unless it is segments joined by `/` (`isTaskTag`). | `packages/agent-factory/src/actions/action.ts:210-213` |
| [`ActionSpec`](#interface-ActionSpec) | interface | ×1 | ×0 | What an action's JSON holds. | `packages/agent-factory/src/actions/action.ts:47-55` |
| [`ID`](#interface-ID) | constant | ×1 | ×7 |  | `packages/agent-factory/src/actions/action.ts:150` |
| [`JsonSchema`](#interface-JsonSchema) | type | ×1 | ×5 | A JSON schema as an action's spec holds it: read by the help text and the `factory` tool's merged parameters. | `packages/agent-factory/src/actions/action.ts:44` |
| [`Namespace`](#interface-Namespace) | interface | ×1 | ×1 | A namespace module's one value: its actions, its notices and its sentences of the `factory` tool's description. | `packages/agent-factory/src/actions/action.ts:100-106` |
| [`PARAM_DESCRIPTIONS`](#interface-PARAM_DESCRIPTIONS) | constant | ×1 | ×1 | The tool schema's description of each param key two or more offered actions declare: true for every one of them. | `packages/agent-factory/src/actions/action.ts:116-147` |
| [`TAG_FILTER`](#interface-TAG_FILTER) | constant | ×1 | ×2 |  | `packages/agent-factory/src/actions/action.ts:175` |
| [`TASK_REVIEW`](#interface-TASK_REVIEW) | constant | ×1 | ×1 | What a wave task's `review` says, wherever one is written or changed. | `packages/agent-factory/src/actions/action.ts:156` |
| [`WAIT_TIMEOUT_MS`](#interface-WAIT_TIMEOUT_MS) | constant | ×1 | ×5 |  | `packages/agent-factory/src/actions/action.ts:179` |
| [`WAVE_TASK_ITEM`](#interface-WAVE_TASK_ITEM) | constant | ×1 | ×2 | One task of `waves.start` / `waves.add`. | `packages/agent-factory/src/actions/action.ts:173` |
| [`agentActions`](#interface-agentActions) | function | ×1 | ×2 | The action list, one line per action: `name {params} - summary`. With `name`: that action's summary and every param in… | `packages/agent-factory/src/actions/action.ts:252-259` |
| [`primaryWithCheckout`](#interface-primaryWithCheckout) | function | ×1 | ×2 | `primaryOf` where that folder is a checkout; `refused` for a submodule or a bare repository, whose git dir lies… | `packages/agent-factory/src/actions/action.ts:202-207` |
| [`Action`](#interface-Action) | interface | ×0 | ×0 | Methods, so an action of any params and result is an `AnyAction`. | `packages/agent-factory/src/actions/action.ts:58-64` |

<a id="interface-action"></a>

**`action`** · `packages/agent-factory/src/actions/action.ts:83-97` · function · ×22 files · ×84 uses

```ts
export function action<const P extends Properties, R>(declared: ActionDeclaration<P, R>): Action<StaticObject<P>, R>
```

An action; its JSON keeps the key order clients print: summary, help, params, mutates, repair.

<a id="interface-namespace"></a>

**`namespace`** · `packages/agent-factory/src/actions/action.ts:109-111` · function · ×22 files · ×22 uses

```ts
export function namespace<const Actions extends Record<string, AnyAction>>(declared: Namespace<Actions>): Namespace<Actions>
```

`declared` as it is, its action names and types inferred for `ActionName` and `ActionResult`.

<a id="interface-primaryOf"></a>

**`primaryOf`** · `packages/agent-factory/src/actions/action.ts:189-196` · function · ×14 files · ×32 uses

```ts
export async function primaryOf(repo: string, cwd: string | undefined): Promise<string>
```

The primary checkout of the repository `repo` is in.

<a id="interface-REPO"></a>

**`REPO`** · `packages/agent-factory/src/actions/action.ts:149` · constant · ×11 files · ×26 uses

```ts
export const REPO
```

<a id="interface-ActionContext"></a>

**`ActionContext`** · `packages/agent-factory/src/actions/action.ts:35-41` · interface · ×4 files · ×6 uses

```ts
export interface ActionContext
```

`cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the
environment of every runner the action starts (undefined: `process.env`). `origin`: the calling Pi session's id
(`tasks.start` and `waves.start` record it); the CLI gives none. `sender`: who a message to a task is from: the
orchestrator when its `factory` tool calls.

<a id="interface-AnyAction"></a>

**`AnyAction`** · `packages/agent-factory/src/actions/action.ts:67` · type · ×3 files · ×7 uses

```ts
export type AnyAction
```

An action as the core and the `factory` tool call it: params checked by the schema, result plain JSON.

<a id="interface-QUESTION_ID"></a>

**`QUESTION_ID`** · `packages/agent-factory/src/actions/action.ts:154` · constant · ×2 files · ×2 uses

```ts
export const QUESTION_ID
```

The question a message answers, as the pools name it to its recipient.

<a id="interface-TAG"></a>

**`TAG`** · `packages/agent-factory/src/actions/action.ts:174` · constant · ×2 files · ×3 uses

```ts
export const TAG
```

<a id="interface-WAVE_ID"></a>

**`WAVE_ID`** · `packages/agent-factory/src/actions/action.ts:151` · constant · ×2 files · ×9 uses

```ts
export const WAVE_ID
```

<a id="interface-repoPath"></a>

**`repoPath`** · `packages/agent-factory/src/actions/action.ts:182-186` · function · ×2 files · ×2 uses

```ts
export function repoPath(repo: string, cwd: string | undefined): string
```

`repo` resolved against `cwd`; a relative one without `cwd` is `invalid`.

<a id="interface-tagParam"></a>

**`tagParam`** · `packages/agent-factory/src/actions/action.ts:210-213` · function · ×2 files · ×5 uses

```ts
export function tagParam(name: ActionName, tag: string | undefined): string | undefined
```

A tag param, `invalid` unless it is segments joined by `/` (`isTaskTag`).

<a id="interface-ActionSpec"></a>

**`ActionSpec`** · `packages/agent-factory/src/actions/action.ts:47-55` · interface · ×1 files · ×0 uses

```ts
export interface ActionSpec
```

What an action's JSON holds.

<a id="interface-ID"></a>

**`ID`** · `packages/agent-factory/src/actions/action.ts:150` · constant · ×1 files · ×7 uses

```ts
export const ID
```

<a id="interface-JsonSchema"></a>

**`JsonSchema`** · `packages/agent-factory/src/actions/action.ts:44` · type · ×1 files · ×5 uses

```ts
export type JsonSchema
```

A JSON schema as an action's spec holds it: read by the help text and the `factory` tool's merged parameters.

<a id="interface-Namespace"></a>

**`Namespace`** · `packages/agent-factory/src/actions/action.ts:100-106` · interface · ×1 files · ×1 uses

```ts
export interface Namespace<Actions extends Record<string, AnyAction>>
```

A namespace module's one value: its actions, its notices and its sentences of the `factory` tool's description.

<a id="interface-PARAM_DESCRIPTIONS"></a>

**`PARAM_DESCRIPTIONS`** · `packages/agent-factory/src/actions/action.ts:116-147` · constant · ×1 files · ×1 uses

```ts
export const PARAM_DESCRIPTIONS: Readonly<Record<string, string>>
```

The tool schema's description of each param key two or more offered actions declare: true for every one of them.

<a id="interface-TAG_FILTER"></a>

**`TAG_FILTER`** · `packages/agent-factory/src/actions/action.ts:175` · constant · ×1 files · ×2 uses

```ts
export const TAG_FILTER
```

<a id="interface-TASK_REVIEW"></a>

**`TASK_REVIEW`** · `packages/agent-factory/src/actions/action.ts:156` · constant · ×1 files · ×1 uses

```ts
export const TASK_REVIEW
```

What a wave task's `review` says, wherever one is written or changed.

<a id="interface-WAIT_TIMEOUT_MS"></a>

**`WAIT_TIMEOUT_MS`** · `packages/agent-factory/src/actions/action.ts:179` · constant · ×1 files · ×5 uses

```ts
export const WAIT_TIMEOUT_MS
```

<a id="interface-WAVE_TASK_ITEM"></a>

**`WAVE_TASK_ITEM`** · `packages/agent-factory/src/actions/action.ts:173` · constant · ×1 files · ×2 uses

```ts
export const WAVE_TASK_ITEM
```

One task of `waves.start` / `waves.add`.

<a id="interface-agentActions"></a>

**`agentActions`** · `packages/agent-factory/src/actions/action.ts:252-259` · function · ×1 files · ×2 uses

```ts
export function agentActions(actions: Readonly<Record<string, ActionSpec>>, name?: string): string
```

The action list, one line per action: `name {params} - summary`. With `name`: that action's summary and every param
in full (type, bounds, description, nested fields), then its `help` text.

<a id="interface-primaryWithCheckout"></a>

**`primaryWithCheckout`** · `packages/agent-factory/src/actions/action.ts:202-207` · function · ×1 files · ×2 uses

```ts
export async function primaryWithCheckout(repo: string, cwd: string | undefined): Promise<string>
```

`primaryOf` where that folder is a checkout; `refused` for a submodule or a bare repository, whose git dir lies elsewhere: git run
in the folder above it would act on the repository around it.

<a id="interface-Action"></a>

**`Action`** · `packages/agent-factory/src/actions/action.ts:58-64` · interface · ×0 files · ×0 uses

```ts
export interface Action<P, R> extends ActionSpec
```

Methods, so an action of any params and result is an `AnyAction`.
