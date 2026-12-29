# `packages/agent-factory/src/base/models.ts`

Keeps the user's list of models the factory may use, and the /factory models command that edits it.

The list is one per user. A wave is refused before it starts when the list is empty or its coder, reviewer or orchestrator model is missing from it, a task outside a wave when its coder model is; the models of scouts, the architect and workspace reviews are not checked against it.

Consumes:
- Pi's command context: its model picker, available models and notifications

Provides:
- A refusal that names the offending role or tier and the command that fixes it
- Listing, adding, removing and replacing models from within Pi
- The one split of a `provider/model` id into its halves, at the first slash, the provider null without one

Invariants:
- Every entry has the `provider/model` form; repeats are dropped, the first kept

State:
- `<factory home>/models.yaml`, written atomically

Facts:
- A missing or empty file is an empty list, while an invalid file is an error naming the file
- The picker opens only for `add` without an id in the terminal UI; elsewhere that is a usage error
- The file itself imports no npm package, but the settings module it imports does

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`requireModels`](#interface-requireModels) | function | ×3 | ×4 | Refuses (`refused`, one sentence) when the list is empty or a given model is not on it, naming it by its key (a role or… | `packages/agent-factory/src/base/models.ts:59-67` |
| [`splitModelId`](#interface-splitModelId) | function | ×3 | ×4 | The two halves of a `provider/model` id, split at the first slash (a model's name may hold more); `provider` null… | `packages/agent-factory/src/base/models.ts:17-20` |
| [`loadModels`](#interface-loadModels) | function | ×1 | ×2 | A missing or empty file is `[]`. An invalid file throws an `Error` naming the file. | `packages/agent-factory/src/base/models.ts:39-48` |
| [`modelsCommand`](#interface-modelsCommand) | function | ×1 | ×1 | `/factory models [add &lt;id> \| remove &lt;id> \| set &lt;id> ...]`; no args lists them. Reports through `ctx.ui.notify`. | `packages/agent-factory/src/base/models.ts:92-125` |
| [`saveModels`](#interface-saveModels) | function | ×1 | ×1 | Checks each id (`provider/model`, else `invalid`), drops repeats (first one kept), writes atomically. | `packages/agent-factory/src/base/models.ts:51-53` |
| [`MODEL_ID`](#interface-MODEL_ID) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/models.ts:14` |
| [`ModelsCommandContext`](#interface-ModelsCommandContext) | interface | ×0 | ×0 | What `modelsCommand` uses of Pi's command context (`ExtensionCommandContext` fits it). | `packages/agent-factory/src/base/models.ts:70-78` |
| [`modelsPath`](#interface-modelsPath) | function | ×0 | ×0 |  | `packages/agent-factory/src/base/models.ts:26-28` |

<a id="interface-requireModels"></a>

**`requireModels`** · `packages/agent-factory/src/base/models.ts:59-67` · function · ×3 files · ×4 uses

```ts
export async function requireModels(models: Record<string, string | undefined>): Promise<void>
```

Refuses (`refused`, one sentence) when the list is empty or a given model is not on it, naming it by its key (a
role or a tier). A key without a model passes.

<a id="interface-splitModelId"></a>

**`splitModelId`** · `packages/agent-factory/src/base/models.ts:17-20` · function · ×3 files · ×4 uses

```ts
export function splitModelId(modelId: string): { provider: string | null; model: string }
```

The two halves of a `provider/model` id, split at the first slash (a model's name may hold more); `provider` null without one.

<a id="interface-loadModels"></a>

**`loadModels`** · `packages/agent-factory/src/base/models.ts:39-48` · function · ×1 files · ×2 uses

```ts
export async function loadModels(): Promise<string[]>
```

A missing or empty file is `[]`. An invalid file throws an `Error` naming the file.

<a id="interface-modelsCommand"></a>

**`modelsCommand`** · `packages/agent-factory/src/base/models.ts:92-125` · function · ×1 files · ×1 uses

```ts
export async function modelsCommand(args: string, ctx: ModelsCommandContext): Promise<void>
```

`/factory models [add <id> | remove <id> | set <id> ...]`; no args lists them. Reports through `ctx.ui.notify`.

<a id="interface-saveModels"></a>

**`saveModels`** · `packages/agent-factory/src/base/models.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function saveModels(models: string[]): Promise<void>
```

Checks each id (`provider/model`, else `invalid`), drops repeats (first one kept), writes atomically.

<a id="interface-MODEL_ID"></a>

**`MODEL_ID`** · `packages/agent-factory/src/base/models.ts:14` · constant · ×0 files · ×0 uses

```ts
export const MODEL_ID
```

<a id="interface-ModelsCommandContext"></a>

**`ModelsCommandContext`** · `packages/agent-factory/src/base/models.ts:70-78` · interface · ×0 files · ×0 uses

```ts
export interface ModelsCommandContext
```

What `modelsCommand` uses of Pi's command context (`ExtensionCommandContext` fits it).

<a id="interface-modelsPath"></a>

**`modelsPath`** · `packages/agent-factory/src/base/models.ts:26-28` · function · ×0 files · ×0 uses

```ts
export function modelsPath(): string
```
