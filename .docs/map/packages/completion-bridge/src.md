# `packages/completion-bridge/src`

?

## Parent

- [`packages/completion-bridge/`](../completion-bridge.md)

## Contents

| Name                                 | Description |
| ------------------------------------ | --- |
| [`conformance/`](src/conformance.md) | ? |
| [`omp/`](src/omp.md)                 | ? |
| [`pi/`](src/pi.md)                   | ? |
| [`contract.ts`](src/contract.ts.md)  | Defines what every chat-completion adapter must offer: request and answer shapes, operations and the error type. |
| [`index.ts`](src/index.ts.md)        | Main entry of completion-bridge: the engine-neutral contract and the router between the adapters. |
| [`route.ts`](src/route.ts.md)        | Decides which engine runs each chat completion: Anthropic models on OMP when present, all others on Pi. |

## Entry points

- [`packages/completion-bridge/src/index.ts`](src/index.ts.md) — Package entry `completion-bridge`: contract and routing
