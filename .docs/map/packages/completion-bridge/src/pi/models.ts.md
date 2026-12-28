# `packages/completion-bridge/src/pi/models.ts`

Lists and looks up the models the app may use through Pi, limited to the allowed providers.

Pi knows more models than the app should offer. This file decides which providers and models count: Anthropic, every provider with an API key (custom ones such as Ollama too), never OpenAI Codex, and of Mistral only what the user's plan contains, where a list of that plan exists.

Consumes:
- Pi's model collection and login state
- `vibe-plan-models.json` in Pi's agent folder (`PI_CODING_AGENT_DIR`, else `~/.pi/agent`): the Mistral models on the user's plan, written by `~/.os/scripts/sync-vibe-models.mjs` outside the repository; an absent file means no restriction, an unreadable or damaged one serves no Mistral model and logs a warning without its content

Provides:
- The model catalogue with context size, input kinds and thinking levels
- Lookup by `<provider>/<model>` or bare model id; a missing id is a 400, an unknown or excluded model a 404

Invariants:
- Listing needs a usable login, lookup does not for Anthropic: its models resolve without one

Facts:
- A bare model id takes the first match over all providers; when that one is excluded, no other provider is tried
- The plan file is read at most once per listing or lookup, and only when a Mistral model is checked, so a change applies without a restart
- The agent folder comes from the Pi SDK's `getAgentDir`, because this package does not import harness-bridge
- The bridge filters by the plan because Pi cannot hide built-in models

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)
- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findServedModel`](#interface-findServedModel) | function | ×1 | ×1 | Look up `&lt;provider>/&lt;model>` (or a bare model id, first match) among the listed providers. | `packages/completion-bridge/src/pi/models.ts:42-50` |
| [`listedModels`](#interface-listedModels) | function | ×1 | ×1 | The models with a usable login. | `packages/completion-bridge/src/pi/models.ts:61-82` |
| [`resolveModel`](#interface-resolveModel) | function | ×1 | ×1 | The model a request names; `id` comes from an unvalidated body. | `packages/completion-bridge/src/pi/models.ts:53-58` |

<a id="interface-findServedModel"></a>

**`findServedModel`** · `packages/completion-bridge/src/pi/models.ts:42-50` · function · ×1 files · ×1 uses

```ts
export async function findServedModel(models: Models, id: string): Promise<Model<Api> | undefined>
```

Look up `<provider>/<model>` (or a bare model id, first match) among the listed providers.

<a id="interface-listedModels"></a>

**`listedModels`** · `packages/completion-bridge/src/pi/models.ts:61-82` · function · ×1 files · ×1 uses

```ts
export async function listedModels(models: Models): Promise<CompletionModel[]>
```

The models with a usable login.

<a id="interface-resolveModel"></a>

**`resolveModel`** · `packages/completion-bridge/src/pi/models.ts:53-58` · function · ×1 files · ×1 uses

```ts
export async function resolveModel(models: Models, id: unknown): Promise<Model<Api>>
```

The model a request names; `id` comes from an unvalidated body.
