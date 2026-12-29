# `src/frontend/features/navigation/formatReset.ts`

Writes the minutes until a usage limit resets in their two largest units, such as `2d 5h`.

Consumes:
- A number of minutes

Provides:
- A short duration text; a zero second unit is left out, and from a day on the minutes are dropped

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imported by

- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](ClaudeAccounts.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](ProviderUsage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatReset`](#interface-formatReset) | function | ×2 | ×2 | `minutes` in their two largest units, e.g. `2d 5h`. | `src/frontend/features/navigation/formatReset.ts:4-10` |

<a id="interface-formatReset"></a>

**`formatReset`** · `src/frontend/features/navigation/formatReset.ts:4-10` · function · ×2 files · ×2 uses

```ts
export function formatReset(minutes: number): string
```

`minutes` in their two largest units, e.g. `2d 5h`.
