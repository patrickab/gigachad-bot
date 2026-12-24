# `genai-host/src/engine/piService.ts`

Small keeper process that starts the shared agent engine and brings it back when it crashed or is outdated.
Entry: Pi engine keeper process

The engine belongs to the service unit of the process that starts it. If genai-host did that, its next restart would end running agent turns. So this keeper, in a unit of its own, is the one process of gigachad that starts or replaces the engine, and it connects again every 2 seconds.

Consumes:
- harness-bridge's connect function, which starts, finds or replaces the engine service
- Its own environment, with the gateway address and token, which the engine inherits

Provides:
- A running engine for genai-host to connect to, brought back within a few seconds after it ended
- The ready signal to systemd after the first successful connection

Invariants:
- It connects with the same default directories as genai-host, so both reach the one engine
- The connect interval stays well below the time genai-host's calls wait for the engine
- A failed connection is logged and tried again, never a reason to exit
- The systemd notify socket is removed from its environment before the engine starts, so the engine does not inherit it

Facts:
- Ending this process leaves the engine running
- After a harness-bridge update an older engine is replaced only once it is idle, on a later round

## Directory

- [`genai-host/src/engine/`](../engine.md)
