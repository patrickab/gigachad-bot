# `src/frontend/lib/domain/decisions.ts`

Wire shapes of the decision asks and "Decided for you" API (`/api/decisions`, contract decision-asks-api): the…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../client/generated/openapi.ts.md)

## Imported by

- [`src/frontend/features/pi/DecideInbox.tsx`](../../features/pi/DecideInbox.tsx.md)
- [`src/frontend/features/pi/DecidedForYou.tsx`](../../features/pi/DecidedForYou.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/decideInbox.ts`](../../features/pi/decideInbox.ts.md)
- [`src/frontend/lib/client/api/decisions.ts`](../client/api/decisions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Ask`](#interface-Ask) | type | ×4 | ×10 | A structured ask; `answer` and `delivery` are null while it is open. | `src/frontend/lib/domain/decisions.ts:10` |
| [`AskAnswerChoice`](#interface-AskAnswerChoice) | type | ×2 | ×3 | Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else). | `src/frontend/lib/domain/decisions.ts:13` |
| [`DecidedEntry`](#interface-DecidedEntry) | type | ×2 | ×8 | A decision taken without the owner; `id` is `recorded:&lt;uuid>` or `factory:&lt;key>`. | `src/frontend/lib/domain/decisions.ts:18` |
| [`Overrule`](#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:15` |
| [`OverruleRequest`](#interface-OverruleRequest) | type | ×1 | ×1 | `decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet. | `src/frontend/lib/domain/decisions.ts:21` |

<a id="interface-Ask"></a>

**`Ask`** · `src/frontend/lib/domain/decisions.ts:10` · type · ×4 files · ×10 uses

```ts
export type Ask
```

A structured ask; `answer` and `delivery` are null while it is open.

<a id="interface-AskAnswerChoice"></a>

**`AskAnswerChoice`** · `src/frontend/lib/domain/decisions.ts:13` · type · ×2 files · ×3 uses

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
