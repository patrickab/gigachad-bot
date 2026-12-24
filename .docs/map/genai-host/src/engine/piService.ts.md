# `genai-host/src/engine/piService.ts`

Small keeper process that starts the shared agent engine and brings it back when it crashed or is outdated.
Entry: Pi engine keeper process

Whoever first connects to the engine starts it, and the engine then belongs to that process's service unit. If genai-host did that, its next restart would end running agent turns. This keeper connects first, from a unit of its own, and connects again every 15 seconds.

Consumes:
- harness-bridge's connect function, which starts, finds or replaces the engine service
- Its own environment, with the gateway address and token, which the engine inherits

Provides:
- A running engine for genai-host to connect to
- The ready signal to systemd after the first successful connection

Invariants:
- It connects with the same defaults as genai-host, so both reach the one engine
- A failed connection is logged and tried again, never a reason to exit
- The systemd notify socket is removed from its environment before the engine starts, so the engine does not inherit it

Facts:
- The keeper wins only at start: when the engine ends while genai-host runs, genai-host's next call reconnects within the 15 seconds and starts the engine in its own unit, whose restart then ends every running turn
- Ending this process leaves the engine running
- After a harness-bridge update an older engine is replaced only once it is idle, on a later round

## Directory

- [`genai-host/src/engine/`](../engine.md)
