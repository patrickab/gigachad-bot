# `packages/completion-bridge/src/pi`

Adapter that serves chat completions, the model list and subscription quotas through Pi's model library and logins.

It is the package's always-available engine: it runs every completion that does not go through the OMP tool, and it alone answers which models exist and how much quota is left. It uses the same logins and model files as the Pi sessions on the machine, so a model added there appears without a restart.

The first call loads Pi's runtime, and later calls reload it when `models.json` or `models-store.json` changed on disk; while `models.json` is malformed, the models loaded before stay. A completion looks up the model among the allowed providers, translates the OpenAI-style request for Pi's library and translates the answer back. A provider's refusal before the stream begins rejects with an HTTP status, the provider's own where the error text starts with it (Anthropic, OpenAI-compatible providers, Mistral) and 502 otherwise; a later failure arrives as the stream's last value. Quota readings are cached for 60 seconds, failures included, unless the caller asks for a refresh.

## Boundaries

- The only part of the package's `src/` that may import the Pi SDK
- Writes none of Pi's files except `auth.json`, on a token refresh under Pi's own file lock

## Where to change

- Allow or hide a provider or model: `packages/completion-bridge/src/pi/models.ts`
- Support another request option, or adapt one a provider refuses: `packages/completion-bridge/src/pi/request.ts`
- Change what clients receive for reasoning, tool calls or token usage: `packages/completion-bridge/src/pi/response.ts`
- Pass on the HTTP status of another provider's refusal: `packages/completion-bridge/src/pi/completions.ts`
- Show the quota of another provider: `packages/completion-bridge/src/pi/pi-usage-meters.d.ts`, `packages/completion-bridge/src/pi/usage.ts`

## Parent

- [`packages/completion-bridge/src/`](../src.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`apiCreditsExtension.ts`](pi/apiCreditsExtension.ts.md) | Pi extension of gigachad's agents (chat threads and factory agents): a call refused for its limit goes on, on another… |
| [`completions.ts`](pi/completions.ts.md)                 | Runs one chat completion, streamed or whole, through Pi's model library. |
| [`index.ts`](pi/index.ts.md)                             | Adapter that serves completions, the model list and provider quotas through Pi's own runtime and logins. |
| [`models.ts`](pi/models.ts.md)                           | Lists and looks up the models the app may use through Pi, limited to the allowed providers. |
| [`pi-usage-meters.d.ts`](pi/pi-usage-meters.d.ts.md)     | Hand-written types for the two quota helpers taken from the plain-JavaScript package pi-usage-meters. |
| [`relief.ts`](pi/relief.ts.md)                           | What a call does whose allowance is used up: another Claude account, an API key's credits, or Mistral's API budget. |
| [`request.ts`](pi/request.ts.md)                         | Translates an OpenAI-style chat request into the messages, tools and options Pi's model library expects. |
| [`response.ts`](pi/response.ts.md)                       | Translates the answers of Pi's model library into OpenAI-style completions and stream chunks. |
| [`runtime.ts`](pi/runtime.ts.md)                         | Loads Pi's model runtime for the adapter and reloads it when Pi's model files change on disk. |
| [`usage.ts`](pi/usage.ts.md)                             | Reads how much of the Anthropic and Mistral subscription quotas is used and redeems Anthropic's banked resets. |

## Entry points

- [`packages/completion-bridge/src/pi/index.ts`](pi/index.ts.md) — Package entry `completion-bridge/pi`: creates the Pi bridge

## Imports from

- [`packages/completion-bridge/src/`](../src.md)
