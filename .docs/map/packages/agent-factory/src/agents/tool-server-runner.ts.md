# `packages/agent-factory/src/agents/tool-server-runner.ts`

The machine-wide factory tool server process: two kit MCP servers, a control socket and supervisor notice delivery.

Connects the engine once at top level (exits 1 when null). The kit servers use it to wake (getSession, harnesses, injectContext or steer send); the supervisor's server gets the engine wrapped so a bound supervisor's gigachad id addresses its engine session.

Consumes:
- connectEngine(log)
- createToolServer from harness-bridge/tools
- startThreadSupervisors
- supervisor binding files (readSupervisorBinding) for engineSession

Provides:
- control socket ops issue, bind (optional engineSession), revokeGrant, revoke, wake
- supervisor binding files <factoryHome>/supervisors/<session>.json, engineSession stored only when it differs from session

Invariants:
- A supervisor's tokens, binding file, agent calls and revoke are keyed by session (gigachad's id); its engine calls (workspace at bind, getSession/injectContext/send of a wake) use the binding's engineSession, default session
- The supervisor engine wrapper maps only getSession, injectContext and send: the kit's other engine calls take no session
- The agents' server uses the plain engine: agent thread ids are engine ids
- Started detached by startRunner (own systemd scope when available) with the starter's environment

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/thread-supervisors.ts`](../pi/thread-supervisors.ts.md)
