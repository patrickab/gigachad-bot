# `pi-host/src/gateway`

Serves model completions, the model list and provider quotas over HTTP, and holds the preview model pin.

The backend, LearnHarness and threads' gateway provider reach models here. Package completion-bridge runs the completions; this folder adds the HTTP forms, chooses the package's adapters (Pi, and OMP for Anthropic) and pins every completion to one model in a review preview. The engine bridge reads the same pin.

## Boundaries

- Imports neither Pi's SDK nor anything of OMP: both stay behind package completion-bridge

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`completions.ts`](gateway/completions.ts.md)             | `POST /v1/chat/completions`: OpenAI chat completions over pi-ai, stream and non-stream. |
| [`extension.ts`](gateway/extension.ts.md)                 | Absolute path of the `gateway-provider` Pi extension that points a Pi child at this pi-host's `/v1`. |
| [`index.ts`](gateway/index.ts.md)                         | HTTP routes for model completions (/v1/models, /v1/chat/completions) and provider quota (/usage). |
| [`models.ts`](gateway/models.ts.md)                       | Model listing and lookup for the completion gateway, limited to the allowed providers and the user's Vibe plan. |
| [`omp.ts`](gateway/omp.ts.md)                             | OMP gateway: Anthropic chat completions through `omp auth-gateway`, the path that worked before the Pi migration. |
| [`openai.ts`](gateway/openai.ts.md)                       | OpenAI chat-completions wire types the gateway accepts and the HTTP error it maps to a status. |
| [`pi-usage-meters.d.ts`](gateway/pi-usage-meters.d.ts.md) | Types for the two `pi-usage-meters` core helpers pi-host uses (the package ships plain JS). |
| [`previewModel.ts`](gateway/previewModel.ts.md)           | Environment pin (GIGACHAD_PREVIEW_MODEL) that forces every model call of one pi-host onto a single model. |
| [`request.ts`](gateway/request.ts.md)                     | OpenAI request -> pi-ai context and stream options. |
| [`response.ts`](gateway/response.ts.md)                   | pi-ai results -> OpenAI chat-completion bodies and SSE chunks. |
| [`runtime.ts`](gateway/runtime.ts.md)                     | Pi's model runtime for the gateway and /usage: Pi's registry, `auth.json` and token refresh. |
| [`usage.ts`](gateway/usage.ts.md)                         | `GET /usage`: the subscription quota of every configured provider, cached process-wide for 60 s. |

## Imports from

- [`pi-host/src/`](../src.md)

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/engine/`](engine.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_MODEL`](gateway/previewModel.ts.md#interface-PREVIEW_MODEL) | constant | ×1 | ×1 | This pi-host's pinned model, undefined when not pinned. | `pi-host/src/gateway/previewModel.ts:41` |
| [`handleGateway`](gateway/index.ts.md#interface-handleGateway) | constant | ×1 | ×1 | Completion gateway (/v1/models, /v1/chat/completions) and /usage over Pi's runtime, Anthropic completions through OMP… | `pi-host/src/gateway/index.ts:60` |
| [`stopOmp`](gateway/omp.ts.md#interface-stopOmp) | function | ×1 | ×1 | Stop the OMP services this process started. | `pi-host/src/gateway/omp.ts:62-64` |

**`PREVIEW_MODEL`** · `pi-host/src/gateway/previewModel.ts:41` · constant · ×1 files · ×1 uses

```ts
export const PREVIEW_MODEL: string | undefined
```

This pi-host's pinned model, undefined when not pinned.

**`handleGateway`** · `pi-host/src/gateway/index.ts:60` · constant · ×1 files · ×1 uses

```ts
export const handleGateway: GatewayHandler
```

Completion gateway (/v1/models, /v1/chat/completions) and /usage over Pi's runtime, Anthropic completions through OMP when installed.

**`stopOmp`** · `pi-host/src/gateway/omp.ts:62-64` · function · ×1 files · ×1 uses

```ts
export function stopOmp(): void
```

Stop the OMP services this process started.
