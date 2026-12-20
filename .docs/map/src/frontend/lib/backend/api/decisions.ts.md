# `src/frontend/lib/backend/api/decisions.ts`

Decision asks and "Decided for you" routes (`/api/decisions`, contract decision-asks-api): one function per route.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../domain/decisions.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`answerAsk`](#interface-answerAsk) | function | ×1 | ×1 | Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered. | `src/frontend/lib/backend/api/decisions.ts:23-25` |
| [`listDecided`](#interface-listDecided) | function | ×1 | ×1 | Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. | `src/frontend/lib/backend/api/decisions.ts:28-31` |
| [`listOpenAsks`](#interface-listOpenAsks) | function | ×1 | ×1 | The open asks, oldest first. | `src/frontend/lib/backend/api/decisions.ts:13-16` |
| [`overruleDecided`](#interface-overruleDecided) | function | ×1 | ×1 | Stores the overrule, then delivers it to the decider. 409 once overruled. | `src/frontend/lib/backend/api/decisions.ts:38-40` |
| [`createAsk`](#interface-createAsk) | function | ×0 | ×0 |  | `src/frontend/lib/backend/api/decisions.ts:8-10` |
| [`getAsk`](#interface-getAsk) | function | ×0 | ×0 |  | `src/frontend/lib/backend/api/decisions.ts:18-20` |
| [`recordDecided`](#interface-recordDecided) | function | ×0 | ×0 |  | `src/frontend/lib/backend/api/decisions.ts:33-35` |

<a id="interface-answerAsk"></a>

**`answerAsk`** · `src/frontend/lib/backend/api/decisions.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function answerAsk(askId: string, choice: AskAnswerChoice): Promise<Ask>
```

Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered.

<a id="interface-listDecided"></a>

**`listDecided`** · `src/frontend/lib/backend/api/decisions.ts:28-31` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]>
```

Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first.

<a id="interface-listOpenAsks"></a>

**`listOpenAsks`** · `src/frontend/lib/backend/api/decisions.ts:13-16` · function · ×1 files · ×1 uses

```ts
export async function listOpenAsks(): Promise<Ask[]>
```

The open asks, oldest first.

<a id="interface-overruleDecided"></a>

**`overruleDecided`** · `src/frontend/lib/backend/api/decisions.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Stores the overrule, then delivers it to the decider. 409 once overruled.

<a id="interface-createAsk"></a>

**`createAsk`** · `src/frontend/lib/backend/api/decisions.ts:8-10` · function · ×0 files · ×0 uses

```ts
export async function createAsk(ask: NewAsk): Promise<Ask>
```

<a id="interface-getAsk"></a>

**`getAsk`** · `src/frontend/lib/backend/api/decisions.ts:18-20` · function · ×0 files · ×0 uses

```ts
export async function getAsk(askId: string): Promise<Ask>
```

<a id="interface-recordDecided"></a>

**`recordDecided`** · `src/frontend/lib/backend/api/decisions.ts:33-35` · function · ×0 files · ×0 uses

```ts
export async function recordDecided(entry: NewDecidedEntry): Promise<DecidedEntry>
```
