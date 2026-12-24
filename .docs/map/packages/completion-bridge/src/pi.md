# `packages/completion-bridge/src/pi`

?

## Parent

- [`packages/completion-bridge/src/`](../src.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`completions.ts`](pi/completions.ts.md)             | Runs one chat completion, streamed or whole, through Pi's model library. |
| [`index.ts`](pi/index.ts.md)                         | Adapter that serves completions, the model list and provider quotas through Pi's own runtime and logins. |
| [`models.ts`](pi/models.ts.md)                       | Lists and looks up the models the app may use through Pi, limited to the allowed providers. |
| [`pi-usage-meters.d.ts`](pi/pi-usage-meters.d.ts.md) | Hand-written types for the two quota helpers taken from the plain-JavaScript package pi-usage-meters. |
| [`request.ts`](pi/request.ts.md)                     | Translates an OpenAI-style chat request into the messages, tools and options Pi's model library expects. |
| [`response.ts`](pi/response.ts.md)                   | Translates the answers of Pi's model library into OpenAI-style completions and stream chunks. |
| [`runtime.ts`](pi/runtime.ts.md)                     | Loads Pi's model runtime for the adapter and reloads it when Pi's model files change on disk. |
| [`usage.ts`](pi/usage.ts.md)                         | Reads how much of the Anthropic and Mistral subscription quotas is used, cached for 60 seconds. |

## Entry points

- [`packages/completion-bridge/src/pi/index.ts`](pi/index.ts.md) — Package entry `completion-bridge/pi`: creates the Pi bridge

## Imports from

- [`packages/completion-bridge/src/`](../src.md)
