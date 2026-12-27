# `packages/agent-factory/scripts/measure-follow.ts`

Benchmark of what following an agent thread costs per new transcript entry as the transcript grows.

Consumes:
- harness-bridge's fake Pi, so no model is called
- `ThreadFollower` of the factory, and the engine service's /proc entry

Provides:
- A table of delay, follower CPU, service CPU and idle page time per transcript size and thread shape

Facts:
- It waits fixed times (SETTLE_MS) for the follower to catch up before measuring

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/agents/thread-transcript.ts`](../src/agents/thread-transcript.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../../harness-bridge/src/pi/client.ts.md)
