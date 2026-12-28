# `packages/completion-bridge/src/pi/apiCreditsExtension.ts`

Pi extension: a call refused for its limit goes on, on another Claude account, an API key's credits or Mistral's API…

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/pi/relief.ts`](relief.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KEY_REFUSED_LIMIT`](#interface-KEY_REFUSED_LIMIT) | constant | ×0 | ×0 | Replaces a key's refusal, which Pi would not repeat, with a rate limit, which it does; never say "billing" here | `packages/completion-bridge/src/pi/apiCreditsExtension.ts:12` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/completion-bridge/src/pi/apiCreditsExtension.ts:37-105` |

<a id="interface-KEY_REFUSED_LIMIT"></a>

**`KEY_REFUSED_LIMIT`** · `packages/completion-bridge/src/pi/apiCreditsExtension.ts:12` · constant · ×0 files · ×0 uses

```ts
export const KEY_REFUSED_LIMIT
```

Replaces a key's refusal, which Pi would not repeat, with a rate limit, which it does; never say "billing" here

<a id="interface-default"></a>

**`default`** · `packages/completion-bridge/src/pi/apiCreditsExtension.ts:37-105` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI): void
```
