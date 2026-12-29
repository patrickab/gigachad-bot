# `packages/completion-bridge/src/pi`

Adapter that serves chat completions, the model list and subscription quotas through Pi's model library and logins.

It runs the package's completions and answers which models exist and how much quota is left, with the same logins and model files as the Pi sessions on the machine, so a model added there appears without a restart. It also holds the way past a used-up allowance, both for these completions and, as a Pi extension, for agents' own Pi processes.

The first call loads Pi's runtime, and later calls reload it when `models.json` or `models-store.json` changed on disk; while `models.json` is malformed, the models loaded before stay. A completion looks up the model among the allowed providers, translates the OpenAI-style request for Pi's library and translates the answer back. A call refused for its limit is repeated as `relief.ts` says: for Anthropic with another Claude account or an API key's credits as the host names them, for Mistral on its API budget once the plan is used up. Otherwise a refusal before the stream begins rejects with an HTTP status, the provider's own where the error tells it and 502 otherwise, and a later failure arrives as the stream's last value. The extension in `apiCreditsExtension.ts` asks genai-host how to go on and reports to it what a call on an API key cost.

## Boundaries

- The only part of the package's `src/` that imports the Pi SDK
- Writes none of Pi's files except `auth.json`, on a token refresh
- Holds no Claude account or API key of its own: the host passes them in, and without them a refused Anthropic call fails

## Where to change

- Allow or hide a provider or model: `packages/completion-bridge/src/pi/models.ts`
- Change what happens when an allowance is used up: `packages/completion-bridge/src/pi/apiCreditsExtension.ts`, `packages/completion-bridge/src/pi/completions.ts`, `packages/completion-bridge/src/pi/relief.ts`
- Support another request option, or adapt one a provider refuses: `packages/completion-bridge/src/pi/request.ts`
- Change what clients receive for reasoning, tool calls or token usage: `packages/completion-bridge/src/pi/response.ts`
- Show the quota of another provider: `packages/completion-bridge/src/pi/pi-usage-meters.d.ts`, `packages/completion-bridge/src/pi/usage.ts`

## Parent

- [`packages/completion-bridge/src/`](../src.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`apiCreditsExtension.ts`](pi/apiCreditsExtension.ts.md) | Pi extension that lets a model call refused for its usage limit go on over another account or a paid budget. |
| [`completions.ts`](pi/completions.ts.md)                 | Runs one chat completion, streamed or whole, through Pi's model library and repeats it past a used-up allowance. |
| [`index.ts`](pi/index.ts.md)                             | Adapter that serves completions, the model list and provider quotas through Pi's own runtime and logins. |
| [`models.ts`](pi/models.ts.md)                           | Lists and looks up the models the app may use through Pi, limited to the allowed providers. |
| [`pi-usage-meters.d.ts`](pi/pi-usage-meters.d.ts.md)     | Hand-written types for the two quota helpers taken from the plain-JavaScript package pi-usage-meters. |
| [`relief.ts`](pi/relief.ts.md)                           | Decides how a model call goes on once its allowance is used up, and recognises refused Anthropic API keys. |
| [`request.ts`](pi/request.ts.md)                         | Translates an OpenAI-style chat request into the messages, tools and options Pi's model library expects. |
| [`response.ts`](pi/response.ts.md)                       | Translates the answers of Pi's model library into OpenAI-style completions and stream chunks. |
| [`runtime.ts`](pi/runtime.ts.md)                         | Loads Pi's model runtime for the adapter and reloads it when Pi's model files change on disk. |
| [`usage.ts`](pi/usage.ts.md)                             | Reads how much of the Anthropic and Mistral subscription quotas is used and redeems Anthropic's banked resets. |

## Entry points

- [`packages/completion-bridge/src/pi/apiCreditsExtension.ts`](pi/apiCreditsExtension.ts.md) — Pi extension that handles a model call refused for its limit
- [`packages/completion-bridge/src/pi/index.ts`](pi/index.ts.md) — Package entry `completion-bridge/pi`: creates the Pi bridge

## Imports from

- [`packages/completion-bridge/src/`](../src.md)
