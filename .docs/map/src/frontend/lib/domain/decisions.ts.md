# `src/frontend/lib/domain/decisions.ts`

Types of the decisions API: decisions taken without the owner, and overruling them.

Consumes:
- The generated API schema; nothing is narrowed or extended here

Provides:
- The frontend's names for a decided entry, an overrule and the overrule request

Facts:
- An overrule request names `session` as the entry shows it: the entries live in the factory, listed per session

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/lib/client/api/decisions.ts`](../client/api/decisions.ts.md)
- [`src/frontend/lib/client/state/threadLists.ts`](../client/state/threadLists.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecidedEntry`](#interface-DecidedEntry) | type | ×3 | ×8 |  | `src/frontend/lib/domain/decisions.ts:8` |
| [`Overrule`](#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:6` |
| [`OverruleRequest`](#interface-OverruleRequest) | type | ×1 | ×1 | `session` as the entry shows it: the entries live in the factory, listed per session. | `src/frontend/lib/domain/decisions.ts:11` |

<a id="interface-DecidedEntry"></a>

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:8` · type · ×3 files · ×8 uses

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
