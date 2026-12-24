# `packages/completion-bridge/src/pi/models.ts`

Lists and looks up the models the app may use through Pi, limited to the allowed providers.

Pi knows more models than the app should offer. This file decides which providers and models count: Anthropic, every provider with an API key (custom ones such as Ollama too), never OpenAI Codex, and of Mistral only what the user's plan contains.

Consumes:
- Pi's model collection and login state
- `vibe-plan-models.json` in Pi's agent folder (`PI_CODING_AGENT_DIR`, else `~/.pi/agent`): the Mistral models on the user's plan, written by a script outside the repository; an absent or unreadable file means no restriction

Provides:
- The model catalogue with context size, input kinds and thinking levels
- Lookup by `<provider>/<model>` or bare model id; a missing id is a 400, an unknown or excluded model a 404

Invariants:
- Listing needs a usable login, lookup does not for Anthropic: its models resolve without one

Facts:
- A bare model id takes the first match over all providers; when that one is excluded, no other provider is tried
- The plan file is read on every check, so a change applies without a restart
- The agent folder comes from the Pi SDK's `getAgentDir`, because this package does not import harness-bridge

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
| [`findServedModel`](#interface-findServedModel) | function | ×1 | ×1 | Look up `&lt;provider>/&lt;model>` (or a bare model id, first match) among the listed providers. | `packages/completion-bridge/src/pi/models.ts:34-42` |
| [`listedModels`](#interface-listedModels) | function | ×1 | ×1 | The models with a usable login, each with its Pi thinking ladder. | `packages/completion-bridge/src/pi/models.ts:53-73` |
| [`resolveModel`](#interface-resolveModel) | function | ×1 | ×1 | The model a request names; `id` comes from an unvalidated body. | `packages/completion-bridge/src/pi/models.ts:45-50` |

<a id="interface-findServedModel"></a>

**`findServedModel`** · `packages/completion-bridge/src/pi/models.ts:34-42` · function · ×1 files · ×1 uses

```ts
export async function findServedModel(models: Models, id: string): Promise<Model<Api> | undefined>
```

Look up `<provider>/<model>` (or a bare model id, first match) among the listed providers.

<a id="interface-listedModels"></a>

**`listedModels`** · `packages/completion-bridge/src/pi/models.ts:53-73` · function · ×1 files · ×1 uses

```ts
export async function listedModels(models: Models): Promise<CompletionModel[]>
```

The models with a usable login, each with its Pi thinking ladder.

<a id="interface-resolveModel"></a>

**`resolveModel`** · `packages/completion-bridge/src/pi/models.ts:45-50` · function · ×1 files · ×1 uses

```ts
export async function resolveModel(models: Models, id: unknown): Promise<Model<Api>>
```

The model a request names; `id` comes from an unvalidated body.
