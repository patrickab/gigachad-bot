# `pi-host/src`

?

## Parent

- [`pi-host/`](../pi-host.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`catalog/`](src/catalog.md)       | ? |
| [`gateway/`](src/gateway.md)       | ? |
| [`host/`](src/host.md)             | ? |
| [`supervisor/`](src/supervisor.md) | ? |
| [`auth.ts`](src/auth.ts.md)        | Bearer tokens and Origin check (M5): loopback is no boundary. |
| [`factory.ts`](src/factory.ts.md)  | Factory routes: the agent-factory package's `factory` CLI, run once per request. pi-host adds no factory logic of its… |
| [`json.ts`](src/json.ts.md)        | True for a plain JSON object (not null, not an array). |
| [`media.ts`](src/media.ts.md)      | Content-addressed store for tool-result images, so frames and history carry a hash instead of inline base64. |
| [`routes.ts`](src/routes.ts.md)    | The `/sessions/:id/…` routes of the Supervisor and the Catalog: one path parser and one method table. |
| [`server.ts`](src/server.ts.md)    | pi-host: Pi session supervisor, completion gateway and usage for gigachad-bot. |
| [`sidecar.ts`](src/sidecar.ts.md)  | Private session state, pin and profile marker (M19, M20, C6, G5) over a Host's sidecar operations. |
