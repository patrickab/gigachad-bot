# `genai-host/src/factoryCli.ts`

Runs actions of the agent factory through its command line, for factory grants and finding explainers.

genai-host imports no factory code, so the command line is its way into the factory.

Consumes:
- The `factory` command: AGENT_FACTORY_CLI, else `factory` on PATH

Provides:
- The action's result, or a `FactoryCliError` with the factory's code, `unavailable` when the command gave no answer

Invariants:
- The command is resolved anew per call, the same way as in src/lib/factory_client/factory_cli.py
- The child gets `env: process.env`: without it Bun passes on variables this process removed, so the perf instance that recording removed would reach the factory's agents and tests
- No error message quotes the command's stdout, which can hold a token

Facts:
- A call is given up after 30 seconds, because a grants call blocks a thread start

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
| [`runFactoryCli`](#interface-runFactoryCli) | function | ×2 | ×3 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`; anything else throws a `FactoryCliError`. | `genai-host/src/factoryCli.ts:31-56` |
| [`FactoryCliError`](#interface-FactoryCliError) | class | ×1 | ×1 | A refused or failed factory action; `code` is the factory's, `unavailable` when the CLI gave no answer. | `genai-host/src/factoryCli.ts:20-28` |

<a id="interface-runFactoryCli"></a>

**`runFactoryCli`** · `genai-host/src/factoryCli.ts:31-56` · function · ×2 files · ×3 uses

```ts
export async function runFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`; anything else throws a `FactoryCliError`.

<a id="interface-FactoryCliError"></a>

**`FactoryCliError`** · `genai-host/src/factoryCli.ts:20-28` · class · ×1 files · ×1 uses

```ts
export class FactoryCliError extends Error
```

A refused or failed factory action; `code` is the factory's, `unavailable` when the CLI gave no answer.
