# `src/t3/contextUsage.ts`

A session's context usage on the t3 fork: the token usage the fork records on each provider turn when it finalizes.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3ProviderTurn`](#interface-T3ProviderTurn) | type | ×1 | ×3 | The fork's provider turn, as far as this module reads it. | `src/t3/contextUsage.ts:22` |
| [`T3RunAttempt`](#interface-T3RunAttempt) | type | ×1 | ×2 | The fork's run attempt, as far as this module reads it. | `src/t3/contextUsage.ts:25` |
| [`T3TokenUsage`](#interface-T3TokenUsage) | type | ×1 | ×2 | The fork's token usage of one provider turn, as far as this module reads it. | `src/t3/contextUsage.ts:19` |
| [`T3UsageRecords`](#interface-T3UsageRecords) | type | ×1 | ×2 | The thread's records a session's context usage is derived from. | `src/t3/contextUsage.ts:28-32` |
| [`sessionContextUsage`](#interface-sessionContextUsage) | function | ×1 | ×1 | The latest token usage of the provider turns no rewind rolled back. | `src/t3/contextUsage.ts:46-48` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/contextUsage.ts:16` |
| [`contextUsage`](#interface-contextUsage) | function | ×0 | ×0 | Rejects `not_found` for an unknown session. | `src/t3/contextUsage.ts:35-43` |

<a id="interface-T3ProviderTurn"></a>

**`T3ProviderTurn`** · `src/t3/contextUsage.ts:22` · type · ×1 files · ×3 uses

```ts
export type T3ProviderTurn
```

The fork's provider turn, as far as this module reads it.

<a id="interface-T3RunAttempt"></a>

**`T3RunAttempt`** · `src/t3/contextUsage.ts:25` · type · ×1 files · ×2 uses

```ts
export type T3RunAttempt
```

The fork's run attempt, as far as this module reads it.

<a id="interface-T3TokenUsage"></a>

**`T3TokenUsage`** · `src/t3/contextUsage.ts:19` · type · ×1 files · ×2 uses

```ts
export type T3TokenUsage
```

The fork's token usage of one provider turn, as far as this module reads it.

<a id="interface-T3UsageRecords"></a>

**`T3UsageRecords`** · `src/t3/contextUsage.ts:28-32` · type · ×1 files · ×2 uses

```ts
export type T3UsageRecords
```

The thread's records a session's context usage is derived from.

<a id="interface-sessionContextUsage"></a>

**`sessionContextUsage`** · `src/t3/contextUsage.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function sessionContextUsage(records: T3UsageRecords): ContextUsage
```

The latest token usage of the provider turns no rewind rolled back.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/contextUsage.ts:16` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-contextUsage"></a>

**`contextUsage`** · `src/t3/contextUsage.ts:35-43` · function · ×0 files · ×0 uses

```ts
export async function contextUsage(wire: Wire, id: SessionId): Promise<ContextUsage>
```

Rejects `not_found` for an unknown session.
