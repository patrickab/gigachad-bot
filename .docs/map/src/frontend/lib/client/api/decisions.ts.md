# `src/frontend/lib/client/api/decisions.ts`

Backend calls to list the decisions the factory's supervisors took for the user and to overrule one.

Consumes:
- Backend routes under `/api/decisions/decided`

Provides:
- The factory's decisions of one session (`origin`), newest first
- Overruling a decision, which tells its decider and answers the updated entry

Facts:
- A second overrule of the same decision is rejected with ApiError 409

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
| [`listDecided`](#interface-listDecided) | function | ×1 | ×1 | The factory's decisions of the session `origin`, newest first. | `src/frontend/lib/client/api/decisions.ts:6-9` |
| [`overruleDecided`](#interface-overruleDecided) | function | ×1 | ×1 | Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled. | `src/frontend/lib/client/api/decisions.ts:12-14` |

<a id="interface-listDecided"></a>

**`listDecided`** · `src/frontend/lib/client/api/decisions.ts:6-9` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string): Promise<DecidedEntry[]>
```

The factory's decisions of the session `origin`, newest first.

<a id="interface-overruleDecided"></a>

**`overruleDecided`** · `src/frontend/lib/client/api/decisions.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled.
