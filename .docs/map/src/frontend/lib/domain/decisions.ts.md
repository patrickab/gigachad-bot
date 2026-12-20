# `src/frontend/lib/domain/decisions.ts`

Wire shapes of the decision asks and "Decided for you" API (`/api/decisions`, contract decision-asks-api): JSON keys…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/pi/DecideInbox.tsx`](../../features/pi/DecideInbox.tsx.md)
- [`src/frontend/features/pi/DecidedForYou.tsx`](../../features/pi/DecidedForYou.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/decideInbox.ts`](../../features/pi/decideInbox.ts.md)
- [`src/frontend/lib/backend/api/decisions.ts`](../backend/api/decisions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Ask`](#interface-Ask) | interface | ×4 | ×16 | A structured ask; `answer` and `delivery` are null while it is open. | `src/frontend/lib/domain/decisions.ts:27-44` |
| [`AskAnswerChoice`](#interface-AskAnswerChoice) | type | ×2 | ×3 | Exactly one: an option's index, or the owner's own non-empty text. | `src/frontend/lib/domain/decisions.ts:56` |
| [`DecidedEntry`](#interface-DecidedEntry) | interface | ×2 | ×12 | A decision taken without the owner; `id` is `recorded:&lt;uuid>` or `factory:&lt;key>`. | `src/frontend/lib/domain/decisions.ts:66-76` |
| [`NewAsk`](#interface-NewAsk) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/decisions.ts:46-53` |
| [`NewDecidedEntry`](#interface-NewDecidedEntry) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/decisions.ts:78-83` |
| [`Overrule`](#interface-Overrule) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:58-63` |
| [`OverruleRequest`](#interface-OverruleRequest) | interface | ×1 | ×1 | `decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet. | `src/frontend/lib/domain/decisions.ts:86-90` |
| [`AskAnswer`](#interface-AskAnswer) | interface | ×0 | ×0 | `option`: index into the ask's options, null for an own answer; `text`: what was delivered. | `src/frontend/lib/domain/decisions.ts:18-22` |
| [`AskOption`](#interface-AskOption) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/decisions.ts:11-15` |
| [`Asker`](#interface-Asker) | interface | ×0 | ×0 | Who asks or decided: a session, a wave or a task; at least one is non-null. | `src/frontend/lib/domain/decisions.ts:5-9` |
| [`Delivery`](#interface-Delivery) | type | ×0 | ×0 |  | `src/frontend/lib/domain/decisions.ts:24` |

<a id="interface-Ask"></a>

**`Ask`** · `src/frontend/lib/domain/decisions.ts:27-44` · interface · ×4 files · ×16 uses

```ts
export interface Ask
```

A structured ask; `answer` and `delivery` are null while it is open.

<a id="interface-AskAnswerChoice"></a>

**`AskAnswerChoice`** · `src/frontend/lib/domain/decisions.ts:56` · type · ×2 files · ×3 uses

```ts
export type AskAnswerChoice
```

Exactly one: an option's index, or the owner's own non-empty text.

<a id="interface-DecidedEntry"></a>

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:66-76` · interface · ×2 files · ×12 uses

```ts
export interface DecidedEntry
```

A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`.

<a id="interface-NewAsk"></a>

**`NewAsk`** · `src/frontend/lib/domain/decisions.ts:46-53` · interface · ×1 files · ×1 uses

```ts
export interface NewAsk
```

<a id="interface-NewDecidedEntry"></a>

**`NewDecidedEntry`** · `src/frontend/lib/domain/decisions.ts:78-83` · interface · ×1 files · ×1 uses

```ts
export interface NewDecidedEntry
```

<a id="interface-Overrule"></a>

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:58-63` · interface · ×1 files · ×2 uses

```ts
export interface Overrule
```

<a id="interface-OverruleRequest"></a>

**`OverruleRequest`** · `src/frontend/lib/domain/decisions.ts:86-90` · interface · ×1 files · ×1 uses

```ts
export interface OverruleRequest
```

`decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet.

<a id="interface-AskAnswer"></a>

**`AskAnswer`** · `src/frontend/lib/domain/decisions.ts:18-22` · interface · ×0 files · ×0 uses

```ts
export interface AskAnswer
```

`option`: index into the ask's options, null for an own answer; `text`: what was delivered.

<a id="interface-AskOption"></a>

**`AskOption`** · `src/frontend/lib/domain/decisions.ts:11-15` · interface · ×0 files · ×0 uses

```ts
export interface AskOption
```

<a id="interface-Asker"></a>

**`Asker`** · `src/frontend/lib/domain/decisions.ts:5-9` · interface · ×0 files · ×0 uses

```ts
export interface Asker
```

Who asks or decided: a session, a wave or a task; at least one is non-null.

<a id="interface-Delivery"></a>

**`Delivery`** · `src/frontend/lib/domain/decisions.ts:24` · type · ×0 files · ×0 uses

```ts
export type Delivery
```
