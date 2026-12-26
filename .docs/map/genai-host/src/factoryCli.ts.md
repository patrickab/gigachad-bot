# `genai-host/src/factoryCli.ts`

Runs one agent-factory action through its command line, for the callers in genai-host.

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/json.ts`](json.ts.md)

## Imported by

- [`genai-host/src/engine/factoryGrants.ts`](engine/factoryGrants.ts.md)
- [`genai-host/src/explainers.ts`](explainers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runFactoryCli`](#interface-runFactoryCli) | function | ×2 | ×3 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`; anything else throws a `FactoryCliError`. | `genai-host/src/factoryCli.ts:29-53` |
| [`FactoryCliError`](#interface-FactoryCliError) | class | ×1 | ×1 | A refused or failed factory action; `code` is the factory's, `unavailable` when the CLI gave no answer. | `genai-host/src/factoryCli.ts:18-26` |

<a id="interface-runFactoryCli"></a>

**`runFactoryCli`** · `genai-host/src/factoryCli.ts:29-53` · function · ×2 files · ×3 uses

```ts
export async function runFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`; anything else throws a `FactoryCliError`.

<a id="interface-FactoryCliError"></a>

**`FactoryCliError`** · `genai-host/src/factoryCli.ts:18-26` · class · ×1 files · ×1 uses

```ts
export class FactoryCliError extends Error
```

A refused or failed factory action; `code` is the factory's, `unavailable` when the CLI gave no answer.
