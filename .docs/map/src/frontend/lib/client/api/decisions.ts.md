# `src/frontend/lib/client/api/decisions.ts`

Backend calls for questions agents ask the user and for decisions they took on the user's behalf.

An ask waits for the user's answer; a "decided for you" entry is a decision already taken that the user can overrule.

Consumes:
- Backend routes under `/api/decisions`

Provides:
- Open asks oldest first, decided entries newest first, and answering or overruling them

Facts:
- The backend stores an answer first and delivers it second: a successful call does not mean the asker got it, the returned `delivery` says so
- A second answer or overrule is rejected with 409
- Factory decisions are listed only when the originating Pi session is named

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../domain/decisions.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`answerAsk`](#interface-answerAsk) | function | ×2 | ×2 | Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered. | `src/frontend/lib/client/api/decisions.ts:15-18` |
| [`listOpenAsks`](#interface-listOpenAsks) | function | ×2 | ×2 | The open asks, oldest first. | `src/frontend/lib/client/api/decisions.ts:9-12` |
| [`listDecided`](#interface-listDecided) | function | ×1 | ×1 | Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. | `src/frontend/lib/client/api/decisions.ts:21-25` |
| [`overruleDecided`](#interface-overruleDecided) | function | ×1 | ×1 | Stores the overrule, then delivers it to the decider. 409 once overruled. | `src/frontend/lib/client/api/decisions.ts:28-30` |

<a id="interface-answerAsk"></a>

**`answerAsk`** · `src/frontend/lib/client/api/decisions.ts:15-18` · function · ×2 files · ×2 uses

```ts
export async function answerAsk(askId: string, choice: AskAnswerChoice): Promise<Ask>
```

Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered.

<a id="interface-listOpenAsks"></a>

**`listOpenAsks`** · `src/frontend/lib/client/api/decisions.ts:9-12` · function · ×2 files · ×2 uses

```ts
export async function listOpenAsks(): Promise<Ask[]>
```

The open asks, oldest first.

<a id="interface-listDecided"></a>

**`listDecided`** · `src/frontend/lib/client/api/decisions.ts:21-25` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]>
```

Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first.

<a id="interface-overruleDecided"></a>

**`overruleDecided`** · `src/frontend/lib/client/api/decisions.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Stores the overrule, then delivers it to the decider. 409 once overruled.
