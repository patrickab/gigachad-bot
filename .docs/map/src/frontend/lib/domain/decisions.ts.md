# `src/frontend/lib/domain/decisions.ts`

Types of the decisions API: questions agents ask the owner, and decisions taken without the owner that can be overruled

These are the frontend's names for what `/api/decisions` sends and accepts. The API client and the factory sidebar's Decide inbox import them from here.

Consumes:
- The generated API schema, which the backend's models own; nothing is narrowed or extended here

Provides:
- Stable names for asks, answers, taken decisions and overrules

Facts:
- An ask is open while its `answer` and `delivery` are null
- An answer is exactly one of an option's index or the owner's own non-empty text; the backend refuses anything else
- An overrule must carry `decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet
- A taken decision's id starts with `recorded:` or `factory:`

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/lib/client/api/decisions.ts`](../client/api/decisions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecidedEntry`](#interface-DecidedEntry) | type | ×2 | ×8 |  | `src/frontend/lib/domain/decisions.ts:8` |
| [`Overrule`](#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:6` |
| [`OverruleRequest`](#interface-OverruleRequest) | type | ×1 | ×1 | `session` as the entry shows it: the entries live in the factory, listed per session. | `src/frontend/lib/domain/decisions.ts:11` |

<a id="interface-DecidedEntry"></a>

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:8` · type · ×2 files · ×8 uses

```ts
export type DecidedEntry
```

<a id="interface-Overrule"></a>

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:6` · type · ×1 files · ×2 uses

```ts
export type Overrule
```

<a id="interface-OverruleRequest"></a>

**`OverruleRequest`** · `src/frontend/lib/domain/decisions.ts:11` · type · ×1 files · ×1 uses

```ts
export type OverruleRequest
```

`session` as the entry shows it: the entries live in the factory, listed per session.
