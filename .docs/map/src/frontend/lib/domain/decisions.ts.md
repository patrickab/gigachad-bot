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

- [`src/frontend/features/factory/panel/DecideInbox.tsx`](../../features/factory/panel/DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](../../features/factory/panel/decideInbox.ts.md)
- [`src/frontend/features/mobile/sessions/OpenAsks.tsx`](../../features/mobile/sessions/OpenAsks.tsx.md)
- [`src/frontend/hooks/useOpenAsks.ts`](../../hooks/useOpenAsks.ts.md)
- [`src/frontend/lib/client/api/decisions.ts`](../client/api/decisions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Ask`](#interface-Ask) | type | ×5 | ×12 | A structured ask; `answer` and `delivery` are null while it is open. | `src/frontend/lib/domain/decisions.ts:10` |
| [`AskAnswerChoice`](#interface-AskAnswerChoice) | type | ×3 | ×4 | Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else). | `src/frontend/lib/domain/decisions.ts:13` |
| [`DecidedEntry`](#interface-DecidedEntry) | type | ×2 | ×8 | A decision taken without the owner; `id` is `recorded:&lt;uuid>` or `factory:&lt;key>`. | `src/frontend/lib/domain/decisions.ts:18` |
| [`Overrule`](#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:15` |
| [`OverruleRequest`](#interface-OverruleRequest) | type | ×1 | ×1 | `decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet. | `src/frontend/lib/domain/decisions.ts:21` |

<a id="interface-Ask"></a>

**`Ask`** · `src/frontend/lib/domain/decisions.ts:10` · type · ×5 files · ×12 uses

```ts
export type Ask
```

A structured ask; `answer` and `delivery` are null while it is open.

<a id="interface-AskAnswerChoice"></a>

**`AskAnswerChoice`** · `src/frontend/lib/domain/decisions.ts:13` · type · ×3 files · ×4 uses

```ts
export type AskAnswerChoice
```

Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else).

<a id="interface-DecidedEntry"></a>

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:18` · type · ×2 files · ×8 uses

```ts
export type DecidedEntry
```

A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`.

<a id="interface-Overrule"></a>

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:15` · type · ×1 files · ×2 uses

```ts
export type Overrule
```

<a id="interface-OverruleRequest"></a>

**`OverruleRequest`** · `src/frontend/lib/domain/decisions.ts:21` · type · ×1 files · ×1 uses

```ts
export type OverruleRequest
```

`decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet.
