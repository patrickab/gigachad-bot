# `packages/completion-bridge/src/pi/relief.ts`

How a call goes on whose allowance is used up: another Claude account, an API key's credits, or Mistral's API budget.

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/apiCreditsExtension.ts`](apiCreditsExtension.ts.md)
- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)
- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isKeyRefused`](#interface-isKeyRefused) | function | ×2 | ×3 | Whether Anthropic refused a call's API key: no credit left, or the key is wrong, revoked or not permitted. | `packages/completion-bridge/src/pi/relief.ts:20-22` |
| [`ReliefDesk`](#interface-ReliefDesk) | type | ×1 | ×2 |  | `packages/completion-bridge/src/pi/relief.ts:8-12` |
| [`createRelief`](#interface-createRelief) | function | ×1 | ×1 |  | `packages/completion-bridge/src/pi/relief.ts:24-46` |
| [`isCreditGone`](#interface-isCreditGone) | function | ×0 | ×0 | Whether Anthropic refused an API key for gone credits or a reached spend limit. | `packages/completion-bridge/src/pi/relief.ts:15-17` |

<a id="interface-isKeyRefused"></a>

**`isKeyRefused`** · `packages/completion-bridge/src/pi/relief.ts:20-22` · function · ×2 files · ×3 uses

```ts
export function isKeyRefused(errorMessage: string | undefined): boolean
```

Whether Anthropic refused a call's API key: no credit left, or the key is wrong, revoked or not permitted.

<a id="interface-ReliefDesk"></a>

**`ReliefDesk`** · `packages/completion-bridge/src/pi/relief.ts:8-12` · type · ×1 files · ×2 uses

```ts
export type ReliefDesk
```

<a id="interface-createRelief"></a>

**`createRelief`** · `packages/completion-bridge/src/pi/relief.ts:24-46` · function · ×1 files · ×1 uses

```ts
export function createRelief(readMistral: () => Promise<UsageReport | undefined>, claudeCredits?: ClaudeCredits): ReliefDesk
```

<a id="interface-isCreditGone"></a>

**`isCreditGone`** · `packages/completion-bridge/src/pi/relief.ts:15-17` · function · ×0 files · ×0 uses

```ts
export function isCreditGone(errorMessage: string | undefined): boolean
```

Whether Anthropic refused an API key for gone credits or a reached spend limit.
