# `src/t3/wireTypes.ts`

Hand-declared encoded JSON shapes of the fork's payloads that the t3 adapter reads.

Only the fields the adapter reads; drift is caught by tests against the real server.

Consumes:
- Fork contracts (orchestrationV2.ts, server.ts) as the source of truth

Provides:
- T3Thread (worktreePath nullable, projectId, providerInstanceId, modelSelection, optional runtimeMode), T3Run, T3ThreadProjection, T3ThreadStreamItem, T3Project {id, workspaceRoot}, T3ShellSnapshot {projects}, T3Provider
- T3ModelSelection {instanceId, model, options?: {id, value}[]}; the thinking level is the option with id thinking

Invariants:
- T3ShellSnapshot types only projects; the shell body also carries threads (sessionListing.ts types those itself)
- T3Thread.runtimeMode approval-required marks a session created with beforeTool (runHooks.ts)

## Directory

- [`src/t3/`](../t3.md)

## Imported by

- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/dialogs.ts`](dialogs.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`src/t3/removeTurn.ts`](removeTurn.ts.md)
- [`src/t3/runHooks.ts`](runHooks.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/sessionSetup.ts`](sessionSetup.ts.md)
- [`src/t3/statusItems.ts`](statusItems.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3Run`](#interface-T3Run) | type | ×11 | ×43 |  | `src/t3/wireTypes.ts:18-31` |
| [`T3Thread`](#interface-T3Thread) | type | ×9 | ×13 |  | `src/t3/wireTypes.ts:47-62` |
| [`T3ThreadProjection`](#interface-T3ThreadProjection) | type | ×8 | ×13 | `orchestration.getThreadProjection` with `SUMMARY_FIELDS`, and the snapshot of `subscribeThread`. | `src/t3/wireTypes.ts:72` |
| [`SUMMARY_FIELDS`](#interface-SUMMARY_FIELDS) | constant | ×5 | ×6 | The projection's record fields a session summary is made of. | `src/t3/wireTypes.ts:74` |
| [`T3Provider`](#interface-T3Provider) | type | ×4 | ×4 | One entry of `server.getConfig`'s `providers`: a provider instance. | `src/t3/wireTypes.ts:97-103` |
| [`T3RunStatus`](#interface-T3RunStatus) | type | ×3 | ×6 |  | `src/t3/wireTypes.ts:6-16` |
| [`T3ThreadStreamItem`](#interface-T3ThreadStreamItem) | type | ×3 | ×9 | One value of the `orchestration.subscribeThread` stream; kinds the adapter does not read are left open. | `src/t3/wireTypes.ts:77-80` |
| [`T3MessageContext`](#interface-T3MessageContext) | type | ×2 | ×3 | `message.dispatch`'s `context`: the records its text references. | `src/t3/wireTypes.ts:37` |
| [`T3ModelSelection`](#interface-T3ModelSelection) | type | ×2 | ×3 |  | `src/t3/wireTypes.ts:45` |
| [`T3Project`](#interface-T3Project) | type | ×2 | ×3 |  | `src/t3/wireTypes.ts:82` |
| [`T3ProviderModel`](#interface-T3ProviderModel) | type | ×2 | ×6 |  | `src/t3/wireTypes.ts:90-94` |
| [`T3ProviderThread`](#interface-T3ProviderThread) | type | ×2 | ×3 | The harness's side of a thread; `nativeId` is what the driver resumes by: Pi's session file, else a session id. | `src/t3/wireTypes.ts:65-69` |
| [`T3RunOutputSubmitted`](#interface-T3RunOutputSubmitted) | type | ×2 | ×2 | Payload of the fork's `run.output-submitted` event. | `src/t3/wireTypes.ts:40` |
| [`T3ContextRecord`](#interface-T3ContextRecord) | type | ×1 | ×1 | One record of `message.dispatch`'s `context`; the fork drops a record it cannot decode without an error. | `src/t3/wireTypes.ts:34` |
| [`T3ModelOptionDescriptor`](#interface-T3ModelOptionDescriptor) | type | ×1 | ×1 | `role: "reasoning"` marks a reasoning control whose id is the agent's own. | `src/t3/wireTypes.ts:88` |
| [`T3ShellSnapshot`](#interface-T3ShellSnapshot) | type | ×1 | ×1 | `GET /api/orchestration/shell`, as far as the adapter reads it. | `src/t3/wireTypes.ts:85` |
| [`T3ModelSelectionOption`](#interface-T3ModelSelectionOption) | type | ×0 | ×0 | One option of a model selection; the thinking level is the option with id `thinking`. | `src/t3/wireTypes.ts:43` |

<a id="interface-T3Run"></a>

**`T3Run`** · `src/t3/wireTypes.ts:18-31` · type · ×11 files · ×43 uses

```ts
export type T3Run
```

<a id="interface-T3Thread"></a>

**`T3Thread`** · `src/t3/wireTypes.ts:47-62` · type · ×9 files · ×13 uses

```ts
export type T3Thread
```

<a id="interface-T3ThreadProjection"></a>

**`T3ThreadProjection`** · `src/t3/wireTypes.ts:72` · type · ×8 files · ×13 uses

```ts
export type T3ThreadProjection
```

`orchestration.getThreadProjection` with `SUMMARY_FIELDS`, and the snapshot of `subscribeThread`.

<a id="interface-SUMMARY_FIELDS"></a>

**`SUMMARY_FIELDS`** · `src/t3/wireTypes.ts:74` · constant · ×5 files · ×6 uses

```ts
export const SUMMARY_FIELDS
```

The projection's record fields a session summary is made of.

<a id="interface-T3Provider"></a>

**`T3Provider`** · `src/t3/wireTypes.ts:97-103` · type · ×4 files · ×4 uses

```ts
export type T3Provider
```

One entry of `server.getConfig`'s `providers`: a provider instance.

<a id="interface-T3RunStatus"></a>

**`T3RunStatus`** · `src/t3/wireTypes.ts:6-16` · type · ×3 files · ×6 uses

```ts
export type T3RunStatus
```

<a id="interface-T3ThreadStreamItem"></a>

**`T3ThreadStreamItem`** · `src/t3/wireTypes.ts:77-80` · type · ×3 files · ×9 uses

```ts
export type T3ThreadStreamItem
```

One value of the `orchestration.subscribeThread` stream; kinds the adapter does not read are left open.

<a id="interface-T3MessageContext"></a>

**`T3MessageContext`** · `src/t3/wireTypes.ts:37` · type · ×2 files · ×3 uses

```ts
export type T3MessageContext
```

`message.dispatch`'s `context`: the records its text references.

<a id="interface-T3ModelSelection"></a>

**`T3ModelSelection`** · `src/t3/wireTypes.ts:45` · type · ×2 files · ×3 uses

```ts
export type T3ModelSelection
```

<a id="interface-T3Project"></a>

**`T3Project`** · `src/t3/wireTypes.ts:82` · type · ×2 files · ×3 uses

```ts
export type T3Project
```

<a id="interface-T3ProviderModel"></a>

**`T3ProviderModel`** · `src/t3/wireTypes.ts:90-94` · type · ×2 files · ×6 uses

```ts
export type T3ProviderModel
```

<a id="interface-T3ProviderThread"></a>

**`T3ProviderThread`** · `src/t3/wireTypes.ts:65-69` · type · ×2 files · ×3 uses

```ts
export type T3ProviderThread
```

The harness's side of a thread; `nativeId` is what the driver resumes by: Pi's session file, else a session id.

<a id="interface-T3RunOutputSubmitted"></a>

**`T3RunOutputSubmitted`** · `src/t3/wireTypes.ts:40` · type · ×2 files · ×2 uses

```ts
export type T3RunOutputSubmitted
```

Payload of the fork's `run.output-submitted` event.

<a id="interface-T3ContextRecord"></a>

**`T3ContextRecord`** · `src/t3/wireTypes.ts:34` · type · ×1 files · ×1 uses

```ts
export type T3ContextRecord
```

One record of `message.dispatch`'s `context`; the fork drops a record it cannot decode without an error.

<a id="interface-T3ModelOptionDescriptor"></a>

**`T3ModelOptionDescriptor`** · `src/t3/wireTypes.ts:88` · type · ×1 files · ×1 uses

```ts
export type T3ModelOptionDescriptor
```

`role: "reasoning"` marks a reasoning control whose id is the agent's own.

<a id="interface-T3ShellSnapshot"></a>

**`T3ShellSnapshot`** · `src/t3/wireTypes.ts:85` · type · ×1 files · ×1 uses

```ts
export type T3ShellSnapshot
```

`GET /api/orchestration/shell`, as far as the adapter reads it.

<a id="interface-T3ModelSelectionOption"></a>

**`T3ModelSelectionOption`** · `src/t3/wireTypes.ts:43` · type · ×0 files · ×0 uses

```ts
export type T3ModelSelectionOption
```

One option of a model selection; the thinking level is the option with id `thinking`.
