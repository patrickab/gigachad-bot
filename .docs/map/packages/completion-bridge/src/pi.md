# `packages/completion-bridge/src/pi`

?

## Parent

- [`packages/completion-bridge/src/`](../src.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`completions.ts`](pi/completions.ts.md)             | One chat completion over pi-ai, stream and non-stream. |
| [`index.ts`](pi/index.ts.md)                         | completion-bridge/pi: completions, the model list and the quota over Pi's own runtime and logins. |
| [`models.ts`](pi/models.ts.md)                       | Model listing and lookup of the Pi adapter, limited to the providers the bridge may serve. |
| [`pi-usage-meters.d.ts`](pi/pi-usage-meters.d.ts.md) | Types for the two `pi-usage-meters` core helpers the Pi adapter uses (the package ships plain JS). |
| [`request.ts`](pi/request.ts.md)                     | Completion request -> pi-ai context and stream options. |
| [`response.ts`](pi/response.ts.md)                   | pi-ai results -> completions and completion chunks. |
| [`runtime.ts`](pi/runtime.ts.md)                     | Pi's model runtime for the Pi adapter: Pi's registry, `auth.json` and token refresh. |
| [`usage.ts`](pi/usage.ts.md)                         | The subscription quota of every configured provider, cached 60 s per `createUsage`. |

## Imports from

- [`packages/completion-bridge/src/`](../src.md)
