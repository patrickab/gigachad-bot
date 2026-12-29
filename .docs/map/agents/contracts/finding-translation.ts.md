# `agents/contracts/finding-translation.ts`

Defines how a cheap model hands over a code review's findings in plain language for the user.

Consumes:
- The hand-over contract type

Provides:
- The `finding_translation` hand-over: a one-sentence summary and per finding the problem and its implications
- The same shapes for the Python models

Facts:
- It is not among the contracts the factory makes tools of: only genai-host's cheap model answers it (index.ts)

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FINDING_TRANSLATION`](#interface-FINDING_TRANSLATION) | constant | ×1 | ×0 |  | `agents/contracts/finding-translation.ts:18-22` |
| [`FindingTranslation`](#interface-FindingTranslation) | type | ×1 | ×0 |  | `agents/contracts/finding-translation.ts:16` |
| [`findingTranslation`](#interface-findingTranslation) | constant | ×1 | ×1 |  | `agents/contracts/finding-translation.ts:11-14` |
| [`translatedFinding`](#interface-translatedFinding) | constant | ×1 | ×1 |  | `agents/contracts/finding-translation.ts:5-9` |

<a id="interface-FINDING_TRANSLATION"></a>

**`FINDING_TRANSLATION`** · `agents/contracts/finding-translation.ts:18-22` · constant · ×1 files · ×0 uses

```ts
export const FINDING_TRANSLATION: AgentContract<FindingTranslation>
```

<a id="interface-FindingTranslation"></a>

**`FindingTranslation`** · `agents/contracts/finding-translation.ts:16` · type · ×1 files · ×0 uses

```ts
export type FindingTranslation
```

<a id="interface-findingTranslation"></a>

**`findingTranslation`** · `agents/contracts/finding-translation.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const findingTranslation
```

<a id="interface-translatedFinding"></a>

**`translatedFinding`** · `agents/contracts/finding-translation.ts:5-9` · constant · ×1 files · ×1 uses

```ts
export const translatedFinding
```
