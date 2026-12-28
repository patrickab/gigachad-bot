# `packages/completion-bridge/src`

Runs chat completions for genai-host behind one interface, through Pi's model library and logins.

genai-host, the service that runs the app's model calls, holds one bridge and does the web side itself. The bridge speaks OpenAI's chat-completions JSON as plain values, so that no type of the engine behind it (the way of reaching language models) reaches the caller.

`contract.ts` fixes what an adapter and the bridge must offer, `pi/` is the adapter that offers it over Pi, and `conformance/` is the suite an adapter has to pass. A failure before the first chunk rejects the call, and a later one arrives as the stream's last value.

## Boundaries

- The contract and the main entry import nothing of Pi; importing the main entry loads no engine
- The bridge answers in plain values: serving them over HTTP as server-sent events with the `[DONE]` marker is the caller's work

## Where to change

- Add another way of reaching models (a new adapter): `packages/completion-bridge/src/conformance`, `packages/completion-bridge/src/contract.ts`
- Change a guarantee every adapter must keep, such as how streams fail: `packages/completion-bridge/src/conformance`, `packages/completion-bridge/src/contract.ts`

## Parent

- [`packages/completion-bridge/`](../completion-bridge.md)

## Contents

| Name                                 | Description |
| ------------------------------------ | --- |
| [`conformance/`](src/conformance.md) | Shared test suite that every chat-completion adapter must pass, so that adapters stay interchangeable. |
| [`pi/`](src/pi.md)                   | Adapter that serves chat completions, the model list and subscription quotas through Pi's model library and logins. |
| [`contract.ts`](src/contract.ts.md)  | Defines what a chat-completion adapter must offer: request and answer shapes, operations and the error type. |
| [`index.ts`](src/index.ts.md)        | Main entry of completion-bridge: passes on the engine-neutral contract of chat completions and nothing else. |

## Entry points

- [`packages/completion-bridge/src/index.ts`](src/index.ts.md) — Package entry `completion-bridge`: the contract
