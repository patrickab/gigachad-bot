# `packages/completion-bridge/src`

Runs chat completions for genai-host behind one interface, whichever engine (Pi or OMP) answers the model call.

genai-host, the service that runs the app's model calls, holds one bridge and never picks an engine itself. An engine is a way of reaching language models: Pi's model library, or the OMP command-line tool, which sends Anthropic subscription requests as its own client.

`contract.ts` fixes what an adapter must offer, and `route.ts` combines the two adapters into the bridge. A request whose model id starts with `anthropic/` goes to OMP when OMP is installed with stored logins and not switched off; every other request goes to Pi, and the model list, model check and quota always come from Pi. A failed OMP call is not retried on Pi: its error reaches the caller. A failure before the first chunk rejects the call, except a stream the provider refuses after OMP's gateway has opened it, which like any later failure ends with a failure as its last value.

## Boundaries

- The contract and the main entry import nothing of Pi or OMP; importing the main entry loads no engine
- The bridge answers in plain values: serving them over HTTP as server-sent events with the `[DONE]` marker is the caller's work

## Where to change

- Change which engine answers a model, or add a third engine: `packages/completion-bridge/src/conformance`, `packages/completion-bridge/src/contract.ts`, `packages/completion-bridge/src/route.ts`
- Change a guarantee every engine must keep, such as how streams fail: `packages/completion-bridge/src/conformance`, `packages/completion-bridge/src/contract.ts`

## Parent

- [`packages/completion-bridge/`](../completion-bridge.md)

## Contents

| Name                                 | Description |
| ------------------------------------ | --- |
| [`conformance/`](src/conformance.md) | Shared test suite that every chat-completion adapter must pass, so that adapters stay interchangeable. |
| [`omp/`](src/omp.md)                 | Adapter that sends Anthropic chat completions through the locally installed OMP command-line tool. |
| [`pi/`](src/pi.md)                   | Adapter that serves chat completions, the model list and subscription quotas through Pi's model library and logins. |
| [`contract.ts`](src/contract.ts.md)  | Defines what every chat-completion adapter must offer: request and answer shapes, operations and the error type. |
| [`index.ts`](src/index.ts.md)        | Main entry of completion-bridge: the engine-neutral contract and the router between the adapters. |
| [`route.ts`](src/route.ts.md)        | Decides which engine runs each chat completion: Anthropic models on OMP when present, all others on Pi. |

## Entry points

- [`packages/completion-bridge/src/index.ts`](src/index.ts.md) — Package entry `completion-bridge`: contract and routing
