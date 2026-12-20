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
| [`Ask`](#interface-Ask) | type | ×4 | ×12 | A structured ask; `answer` and `delivery` are null while it is open. | `src/frontend/lib/domain/decisions.ts:18` |
| [`AskAnswerChoice`](#interface-AskAnswerChoice) | type | ×2 | ×3 | Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else). | `src/frontend/lib/domain/decisions.ts:25` |
| [`DecidedEntry`](#interface-DecidedEntry) | type | ×2 | ×9 | A decision taken without the owner; `id` is `recorded:&lt;uuid>` or `factory:&lt;key>`. | `src/frontend/lib/domain/decisions.ts:30` |
| [`NewAsk`](#interface-NewAsk) | type | ×1 | ×1 |  | `src/frontend/lib/domain/decisions.ts:22` |
| [`NewDecidedEntry`](#interface-NewDecidedEntry) | type | ×1 | ×1 |  | `src/frontend/lib/domain/decisions.ts:32` |
| [`Overrule`](#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:27` |
| [`OverruleRequest`](#interface-OverruleRequest) | type | ×1 | ×1 | `decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet. | `src/frontend/lib/domain/decisions.ts:35` |
| [`AskAnswer`](#interface-AskAnswer) | type | ×0 | ×0 | `option`: index into the ask's options, null for an own answer; `text`: what was delivered. | `src/frontend/lib/domain/decisions.ts:15` |
| [`AskOption`](#interface-AskOption) | type | ×0 | ×0 |  | `src/frontend/lib/domain/decisions.ts:12` |
| [`Asker`](#interface-Asker) | type | ×0 | ×0 | Who asks or decided: a session, a wave or a task; at least one is non-null. | `src/frontend/lib/domain/decisions.ts:10` |
| [`Delivery`](#interface-Delivery) | type | ×0 | ×0 |  | `src/frontend/lib/domain/decisions.ts:20` |

<a id="interface-Ask"></a>

**`Ask`** · `src/frontend/lib/domain/decisions.ts:18` · type · ×4 files · ×12 uses

```ts
export type Ask
```

A structured ask; `answer` and `delivery` are null while it is open.

<a id="interface-AskAnswerChoice"></a>

**`AskAnswerChoice`** · `src/frontend/lib/domain/decisions.ts:25` · type · ×2 files · ×3 uses

```ts
export type AskAnswerChoice
```

Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else).

<a id="interface-DecidedEntry"></a>

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:30` · type · ×2 files · ×9 uses

```ts
export type DecidedEntry
```

A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`.

<a id="interface-NewAsk"></a>

**`NewAsk`** · `src/frontend/lib/domain/decisions.ts:22` · type · ×1 files · ×1 uses

```ts
export type NewAsk
```

<a id="interface-NewDecidedEntry"></a>

**`NewDecidedEntry`** · `src/frontend/lib/domain/decisions.ts:32` · type · ×1 files · ×1 uses

```ts
export type NewDecidedEntry
```

<a id="interface-Overrule"></a>

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:27` · type · ×1 files · ×2 uses

```ts
export type Overrule
```

<a id="interface-OverruleRequest"></a>

**`OverruleRequest`** · `src/frontend/lib/domain/decisions.ts:35` · type · ×1 files · ×1 uses

```ts
export type OverruleRequest
```

`decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet.

<a id="interface-AskAnswer"></a>

**`AskAnswer`** · `src/frontend/lib/domain/decisions.ts:15` · type · ×0 files · ×0 uses

```ts
export type AskAnswer
```

`option`: index into the ask's options, null for an own answer; `text`: what was delivered.

<a id="interface-AskOption"></a>

**`AskOption`** · `src/frontend/lib/domain/decisions.ts:12` · type · ×0 files · ×0 uses

```ts
export type AskOption
```

<a id="interface-Asker"></a>

**`Asker`** · `src/frontend/lib/domain/decisions.ts:10` · type · ×0 files · ×0 uses

```ts
export type Asker
```

Who asks or decided: a session, a wave or a task; at least one is non-null.

<a id="interface-Delivery"></a>

**`Delivery`** · `src/frontend/lib/domain/decisions.ts:20` · type · ×0 files · ×0 uses

```ts
export type Delivery
```
