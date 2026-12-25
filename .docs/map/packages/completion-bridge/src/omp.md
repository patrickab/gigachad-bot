# `packages/completion-bridge/src/omp`

Adapter that sends Anthropic chat completions through the locally installed OMP command-line tool.

OMP sends subscription requests as its own client, which Pi's SDK alone does not, so models named `anthropic/<id>` go through it when it is installed. Without OMP or its stored logins, or when it is switched off, there is no such adapter.

The first completion starts OMP's two local services, a broker that holds the credentials and then a gateway that serves them, or reuses whatever already listens on their addresses. Each completion first checks that the broker still listens and starts it again if not, then the request goes to the gateway unchanged and its event stream comes back as plain values. When the gateway refuses the connection, because the process that started it ended or it crashed, the services are started again and the request is sent once more. A stream that breaks off, or reports the provider's refusal, once the gateway opened it ends with a failure value instead of throwing, while an error status from the gateway rejects; one the caller aborts just ends. A failed start is tried again by the next call, and closing stops only the services this instance started.

## Boundaries

- Must not import the Pi SDK: in the package's `src/` only the Pi adapter does
- Passes request and answer through as they are: no field is validated, added or dropped

## Where to change

- Change how OMP is found, switched off, addressed or started: `packages/completion-bridge/src/omp/services.ts`
- Follow a change in the gateway's stream format: `packages/completion-bridge/src/omp/chunks.ts`

## Parent

- [`packages/completion-bridge/src/`](../src.md)

## Contents

| Name                                | Description |
| ----------------------------------- | --- |
| [`chunks.ts`](omp/chunks.ts.md)     | Turns the OMP gateway's streamed answer into plain chunk values. |
| [`index.ts`](omp/index.ts.md)       | Adapter that runs Anthropic chat completions through the OMP command-line tool's local gateway. |
| [`services.ts`](omp/services.ts.md) | Finds the installed OMP tool and starts and stops its two local services: credential broker and gateway. |

## Entry points

- [`packages/completion-bridge/src/omp/index.ts`](omp/index.ts.md) — Package entry `completion-bridge/omp`: creates the OMP adapter

## Imports from

- [`packages/completion-bridge/src/`](../src.md)
