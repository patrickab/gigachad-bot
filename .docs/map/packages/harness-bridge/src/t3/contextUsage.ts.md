# `packages/harness-bridge/src/t3/contextUsage.ts`

A session's context usage on the t3 fork: the token usage the fork records on each provider turn when it finalizes.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/t3/threadRuns.ts`](threadRuns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3UsageRecords`](#interface-T3UsageRecords) | type | ×4 | ×5 | The thread's records a session's context usage is derived from. | `packages/harness-bridge/src/t3/contextUsage.ts:58-62` |
| [`T3ProviderTurn`](#interface-T3ProviderTurn) | type | ×3 | ×8 | The fork's provider turn, as far as this module and `mapping.ts` read it. | `packages/harness-bridge/src/t3/contextUsage.ts:47-52` |
| [`T3RunAttempt`](#interface-T3RunAttempt) | type | ×2 | ×4 | The fork's run attempt, as far as this module reads it. | `packages/harness-bridge/src/t3/contextUsage.ts:55` |
| [`sessionContextUsage`](#interface-sessionContextUsage) | function | ×2 | ×2 | The latest token usage of the provider turns no rewind rolled back. | `packages/harness-bridge/src/t3/contextUsage.ts:76-78` |
| [`T3TokenUsage`](#interface-T3TokenUsage) | type | ×1 | ×2 | The fork's live token usage of one provider turn, as far as the adapter reads it. The counts are those of the latest… | `packages/harness-bridge/src/t3/contextUsage.ts:24-31` |
| [`T3TurnTokenUsage`](#interface-T3TurnTokenUsage) | type | ×1 | ×2 | The fork's token counts of one provider turn, as far as `mapping.ts` reads them (fork: providerRuntime.ts).… | `packages/harness-bridge/src/t3/contextUsage.ts:38-44` |
| [`contextUsage`](#interface-contextUsage) | function | ×1 | ×1 | Rejects `not_found` for an unknown session. | `packages/harness-bridge/src/t3/contextUsage.ts:65-73` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/contextUsage.ts:17` |

<a id="interface-T3UsageRecords"></a>

**`T3UsageRecords`** · `packages/harness-bridge/src/t3/contextUsage.ts:58-62` · type · ×4 files · ×5 uses

```ts
export type T3UsageRecords
```

The thread's records a session's context usage is derived from.

<a id="interface-T3ProviderTurn"></a>

**`T3ProviderTurn`** · `packages/harness-bridge/src/t3/contextUsage.ts:47-52` · type · ×3 files · ×8 uses

```ts
export type T3ProviderTurn
```

The fork's provider turn, as far as this module and `mapping.ts` read it.

<a id="interface-T3RunAttempt"></a>

**`T3RunAttempt`** · `packages/harness-bridge/src/t3/contextUsage.ts:55` · type · ×2 files · ×4 uses

```ts
export type T3RunAttempt
```

The fork's run attempt, as far as this module reads it.

<a id="interface-sessionContextUsage"></a>

**`sessionContextUsage`** · `packages/harness-bridge/src/t3/contextUsage.ts:76-78` · function · ×2 files · ×2 uses

```ts
export function sessionContextUsage(records: T3UsageRecords): ContextUsage
```

The latest token usage of the provider turns no rewind rolled back.

<a id="interface-T3TokenUsage"></a>

**`T3TokenUsage`** · `packages/harness-bridge/src/t3/contextUsage.ts:24-31` · type · ×1 files · ×2 uses

```ts
export type T3TokenUsage
```

The fork's live token usage of one provider turn, as far as the adapter reads it. The counts are those of the
latest model message (Codex: its `last` bucket); `inputTokens` includes `cachedInputTokens`. Only `mapping.ts`'s
live run usage reads the counts.

<a id="interface-T3TurnTokenUsage"></a>

**`T3TurnTokenUsage`** · `packages/harness-bridge/src/t3/contextUsage.ts:38-44` · type · ×1 files · ×2 uses

```ts
export type T3TurnTokenUsage
```

The fork's token counts of one provider turn, as far as `mapping.ts` reads them (fork: providerRuntime.ts).
`inputTokens` includes cache reads (`cachedInputTokens`) and writes (`cacheCreationTokens`); both counts are
present when `usageStatus` is `complete`.

<a id="interface-contextUsage"></a>

**`contextUsage`** · `packages/harness-bridge/src/t3/contextUsage.ts:65-73` · function · ×1 files · ×1 uses

```ts
export async function contextUsage(wire: Wire, id: SessionId): Promise<ContextUsage>
```

Rejects `not_found` for an unknown session.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/contextUsage.ts:17` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```
