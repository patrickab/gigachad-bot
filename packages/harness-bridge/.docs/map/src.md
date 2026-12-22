# `src`

?

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`conformance/`](src/conformance.md)                | The bun:test suites an engine adapter must pass, run against a ConformanceSubject through the Engine contract only. |
| [`pi/`](src/pi.md)                                  | The Pi engine: answers the Engine contract on Pi's own session files through a service holding Pi RPC processes. |
| [`places/`](src/places.md)                          | ? |
| [`roles/`](src/roles.md)                            | ? |
| [`t3/`](src/t3.md)                                  | Adapter that answers the harness-bridge Engine contract on the t3 fork over its WebSocket RPC and HTTP wire. |
| [`tools/`](src/tools.md)                            | Tool server kit: serves a consumer's tools as one MCP server over loopback HTTP to every thread of every harness |
| [`contextBreakdown.ts`](src/contextBreakdown.ts.md) | The one mapping of a session's used tokens onto the parts of a context breakdown (`contextBreakdown`, capability… |
| [`contract.ts`](src/contract.ts.md)                 | The engine contract: every type consumers and adapters compile against, EngineError, and the PiExtras path rules. |
| [`index.ts`](src/index.ts.md)                       | harness-bridge: the only seam between gigachad-bot / agent-factory and an agent engine. This entry (`harness-bridge`)… |
