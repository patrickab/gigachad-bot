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
| [`contract.ts`](src/contract.ts.md)  | The contract every completion adapter fulfils: OpenAI's chat-completions JSON as plain values, the operations and… |
| [`index.ts`](src/index.ts.md)        | completion-bridge: the seam between genai-host and whatever runs its chat completions. This entry (`completion-bridge`)… |
| [`route.ts`](src/route.ts.md)        | Chooses the adapter of each completion: Anthropic models go to OMP when it is there, everything else to Pi. |
