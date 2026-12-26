# `packages/agent-factory/src/agents/tool-server-runner.ts`

Background process, one per machine, that serves the factory's tools to agent threads and to supervisor threads.
Entry: Machine-wide tool server process: `bun tool-server-runner.ts`, started on demand by its client

Agents running as engine threads reach the factory's tools over MCP, the protocol for offering tools to a model. This process hosts two such servers, one for agents and one for supervisors, and also delivers factory notices to supervisor threads and to engine sessions whose own Pi process is gone. Its client starts it on demand; it stays up until told to stop, or to retire in favour of a process of a newer current release.

Consumes:
- The agent engine, to wake sessions, to read a supervisor's workspace and to inject notices into engine sessions
- The agents' and the supervisor's tool tables
- Control requests over a local socket: issue, bind, revoke, wake and retire
- A thread record's `factoryRoot`: the release whose `agent-call.ts` runs that thread's calls

Provides:
- Tool calls restricted to what a thread's token was granted
- A listing per role and thread for a tool with `listingFor`, and one thread's calls of tools marked `inOrder` in the order the model wrote them
- Supervisor bindings, written when a supervisor grant is bound
- Delivery of notices to bound supervisor threads and to engine sessions without a process
- A retirement that keeps urls, bound tokens, issued grants and running calls
- The announced end of each tool call with its session: the call runs in a child, the notifiers that listen run here

Invariants:
- Agents and supervisors have separate servers with separate tool tables: the supervisor's `factory` is not marked `inOrder`
- Each kept port is a forwarder to the kit server's own port, so a thread's tool address survives a restart
- For a supervisor, tokens and files use gigachad's thread id while engine calls use the engine's own id where it differs
- The stop of both notice deliveries is awaited before the servers and the engine close: a running look still wakes through them. That wait is bounded in the notifier
- A retiring process gives up the lock before the control socket and never unlocks again: the lock is the successor's
- A retiring process stops listening only after the successor was started, and closes its kit servers only after its running calls ended, since closing aborts them

State:
- Issued but unbound grants, in memory only: retirement waits up to 60 seconds for them, any other stop loses them
- Bound tokens and ports in files under the tool server's folder

Facts:
- The forwarders set `reusePort`: the successor listens on the same ports while this process still does
- A call runs from its thread record's release, from this process's root without one on disk; a bound supervisor's from the current release. Listed names and schemas are this process's
- A tool's schema is read from the CLI when a thread first lists it, not at start
- An `issue` asked while retiring is answered by the successor
- The forwarder disables fetch's timeout: a silent long call would otherwise be cut
- Without a reachable engine the process releases its lock and exits with code 1
- The control socket checks no role: that `grants.issue` serves the role supervisor only is the action's schema
- A wake request reaches only agent threads; supervisors are woken by the notice delivery

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
