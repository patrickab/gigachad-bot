# `packages/agent-factory/src/agents/tool-server-runner.ts`

Background process, one per machine, that serves the factory's tools to agent threads and to supervisor threads.
Entry: Machine-wide tool server process: `bun tool-server-runner.ts`, started on demand by its client

Agents running as engine threads reach the factory's tools over MCP, the protocol for offering tools to a model. This process hosts two such servers, one for agents and one for supervisors, and also delivers factory notices to supervisor threads and to engine sessions whose own Pi process is gone. Its client starts it on demand and it stays up until told to stop.

Consumes:
- The agent engine, to wake sessions, to read a supervisor's workspace and to inject notices into engine sessions
- The agents' and the supervisor's tool tables
- Control requests over a local socket: issue, bind, revoke and wake

Provides:
- Tool calls restricted to what a thread's token was granted
- Supervisor bindings, written when a supervisor grant is bound
- Delivery of notices to bound supervisor threads and to engine sessions without a process
- The announced end of each tool call with its session: the call runs in a child, the notifiers that listen run here

Invariants:
- Agents and supervisors need separate servers: one server lists one schema per tool name, and the supervisor's `factory` schema would otherwise reach every thread
- Each server reuses its kept port, so a thread's tool address survives a restart
- For a supervisor, tokens and files use gigachad's thread id while engine calls use the engine's own id where it differs
- The stop of both notice deliveries is awaited before the servers and the engine close: a running look still wakes through them. That wait is bounded in the notifier

State:
- Issued but unbound grants, in memory only: a restart loses them
- Bound tokens and ports in files under the tool server's folder

Facts:
- Each tool call runs in a child process of the code in this process's own checkout or release folder: a tool changed there works at once, but changed names or schemas, and a newly promoted release in another folder, need a restart
- Without a reachable engine the process releases its lock and exits with code 1
- The control socket checks no role: that `grants.issue` serves the role supervisor only is the action's schema
- A wake request reaches only agent threads; supervisors are woken by the notice delivery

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
- [`packages/agent-factory/src/pi/tool.ts`](../pi/tool.ts.md)
