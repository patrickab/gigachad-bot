# `genai-host/src/explainers.ts`

Lets genai-host wake the agent factory's finding explainer or request a clean-up of a repository's findings.

Consumes:
- The agent factory's command line actions `explainers.wake` and `explainers.cleanUp`

Provides:
- Waking that only logs a failure, so a stored finding report never fails because of it
- A clean-up start that rejects when it did not start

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
| [`startCleanUp`](#interface-startCleanUp) | function | ×1 | ×1 | Requests a clean-up of all open findings of `directory`'s repository; a `FactoryCliError` says why it did not. | `genai-host/src/explainers.ts:13-15` |
| [`wakeExplainer`](#interface-wakeExplainer) | function | ×1 | ×1 | Lets the explainer of `directory`'s repository look for waiting findings; a failure is logged, never thrown. | `genai-host/src/explainers.ts:18-24` |

<a id="interface-startCleanUp"></a>

**`startCleanUp`** · `genai-host/src/explainers.ts:13-15` · function · ×1 files · ×1 uses

```ts
export async function startCleanUp(directory: string): Promise<void>
```

Requests a clean-up of all open findings of `directory`'s repository; a `FactoryCliError` says why it did not.

<a id="interface-wakeExplainer"></a>

**`wakeExplainer`** · `genai-host/src/explainers.ts:18-24` · function · ×1 files · ×1 uses

```ts
export async function wakeExplainer(directory: string): Promise<void>
```

Lets the explainer of `directory`'s repository look for waiting findings; a failure is logged, never thrown.
