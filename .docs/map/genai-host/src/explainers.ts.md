# `genai-host/src/explainers.ts`

Lets genai-host wake the agent factory's finding explainer or request a clean-up of a repository's findings.

Consumes:
- The agent factory's command line actions `explainers.wake` and `explainers.cleanUp`

Provides:
- Waking that only logs a failure
- A clean-up start that rejects when it did not start

Invariants:
- `wakeExplainer` runs after a report is stored and must never fail it, while `startCleanUp` must throw

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/factoryCli.ts`](factoryCli.ts.md)

## Imported by

- [`genai-host/src/explorations.ts`](explorations.ts.md)
- [`genai-host/src/tools/findings.ts`](tools/findings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startCleanUp`](#interface-startCleanUp) | function | ×1 | ×1 | Requests a clean-up of all open findings of `directory`'s repository; throws `FactoryCliError` when it did not start. | `genai-host/src/explainers.ts:5-7` |
| [`wakeExplainer`](#interface-wakeExplainer) | function | ×1 | ×1 | Has the explainer of `directory`'s repository look for waiting findings; a failure is logged, never thrown. | `genai-host/src/explainers.ts:10-16` |

<a id="interface-startCleanUp"></a>

**`startCleanUp`** · `genai-host/src/explainers.ts:5-7` · function · ×1 files · ×1 uses

```ts
export async function startCleanUp(directory: string): Promise<void>
```

Requests a clean-up of all open findings of `directory`'s repository; throws `FactoryCliError` when it did not start.

<a id="interface-wakeExplainer"></a>

**`wakeExplainer`** · `genai-host/src/explainers.ts:10-16` · function · ×1 files · ×1 uses

```ts
export async function wakeExplainer(directory: string): Promise<void>
```

Has the explainer of `directory`'s repository look for waiting findings; a failure is logged, never thrown.
