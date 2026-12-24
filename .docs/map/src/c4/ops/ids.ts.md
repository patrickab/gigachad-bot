# `src/c4/ops/ids.ts`

Derives identifiers for new diagram elements, views and files from their titles and makes them unique.

Provides:
- ASCII lowerCamelCase ids that never start with a digit
- A numeric suffix, starting at 2, when an id is taken

Facts:
- A title left without any ASCII letter or digit after accents are stripped gives the id `element`
- Accents are stripped rather than dropping the letter

## Directory

- [`src/c4/ops/`](../ops.md)

## Imported by

- [`src/c4/ops/plan-elements.ts`](plan-elements.ts.md)
- [`src/c4/ops/plan-files.ts`](plan-files.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`idFromTitle`](#interface-idFromTitle) | function | ×2 | ×4 | lowerCamelCase ASCII id from a title: "Payment Service" -> "paymentService". | `src/c4/ops/ids.ts:4-12` |
| [`uniqueId`](#interface-uniqueId) | function | ×2 | ×5 |  | `src/c4/ops/ids.ts:20-25` |
| [`titleFromName`](#interface-titleFromName) | function | ×1 | ×1 | "payment-service" or "paymentService" -> "Payment Service". | `src/c4/ops/ids.ts:15-18` |

<a id="interface-idFromTitle"></a>

**`idFromTitle`** · `src/c4/ops/ids.ts:4-12` · function · ×2 files · ×4 uses

```ts
export function idFromTitle(title: string): string
```

lowerCamelCase ASCII id from a title: "Payment Service" -> "paymentService".

<a id="interface-uniqueId"></a>

**`uniqueId`** · `src/c4/ops/ids.ts:20-25` · function · ×2 files · ×5 uses

```ts
export function uniqueId(base: string, taken: ReadonlySet<string>): string
```

<a id="interface-titleFromName"></a>

**`titleFromName`** · `src/c4/ops/ids.ts:15-18` · function · ×1 files · ×1 uses

```ts
export function titleFromName(name: string): string
```

"payment-service" or "paymentService" -> "Payment Service".
