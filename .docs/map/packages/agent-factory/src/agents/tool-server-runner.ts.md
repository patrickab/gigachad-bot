# `packages/agent-factory/src/agents/tool-server-runner.ts`

Background process, one per machine, that serves the factory's tools to agent threads and holds their messages.
Entry: Machine-wide tool server process: `bun tool-server-runner.ts`, started on demand by its client

Agents running as engine threads reach the factory's tools over MCP, the protocol for offering tools to a model. This process hosts two such servers, one for agents and one for supervisors, holds the one store of the messages agents write each other, and delivers factory notices to supervisor threads and to engine sessions whose own Pi process is gone. Its client starts it on demand; it stays up until told to stop, or to retire in favour of a process of a newer current release.

Consumes:
- The agent engine, to wake sessions, to read a supervisor's workspace and to inject notices into engine sessions
- The agents' and the supervisor's tool tables
- Control requests over a local socket: issue, bind, revoke a grant, revoke a session, messages and retire
- A thread record's `factoryRoot`: the release whose `agent-call.ts` runs that thread's calls
- The kinds of message pools and the reactions to arrived messages, which it hands to the message host
- harness-bridge's tool server kit, which addresses a supervisor's session by the engine id this process names for it

Provides:
- Tool calls restricted to what a thread's token was granted
- The message tool `intercom` on both servers, and under the name `factory_message` for threads an older release granted it, run in this process and seated by the session id the grant is bound to: for a supervisor gigachad's thread id
- Answers to the message client of every other process
- A listing per role for a tool with `listingFor`, and one thread's calls of tools marked `inOrder` in the order the model wrote them
- Supervisor bindings, written when a supervisor grant is bound, dropped with the session's tokens or its last supervisor token
- Delivery of notices to bound supervisor threads and to engine sessions without a process
- A retirement that keeps urls, bound tokens, issued grants, stored messages and running calls
- The announced end of each tool call that runs in a child, with its session: the notifiers that listen run here

Invariants:
- Agents and supervisors have separate servers with separate tool tables: the supervisor's `factory` is not marked `inOrder`
- Each kept port is a forwarder to the kit server's own port, so a thread's tool address survives a restart
- For a supervisor, tokens and files use gigachad's thread id while engine calls use the engine's own id where it differs
- Revoking a supervisor grant waits for a bind still under way before it drops the binding, so that bind cannot leave the binding behind
- The stop of the notice deliveries and the message reactions is awaited before the control socket, the servers and the engine close: a running look still wakes through them and asks for messages here
- The message store closes before the lock is given up, since a successor cannot open a store that is still held
- A retiring process gives up the lock before the control socket and never unlocks again: the lock is the successor's
- A retiring process stops listening only after the successor was started, and closes its kit servers only after its running calls ended, since closing aborts them

State:
- Issued but unbound grants, in memory only: retirement waits up to 60 seconds for them, any other stop loses them
- Which grant each bound grant id names, in memory only: a successor does not know the ids, only the tokens
- Bound tokens, ports and the message store in files under the tool server's folder

Facts:
- Message requests and `intercom` calls that arrive once the store is to close are answered by the successor; on a plain stop they get no answer, and the message client repeats all but calls of the pool tool at the next server
- The forwarders set `reusePort`: the successor listens on the same ports while this process still does
- A call other than the message tool runs from its thread record's release, from this process's root without one on disk; a bound supervisor's from the current release. Listed names and schemas are this process's
- A tool's schema is read from the CLI when a thread first lists it, not at start
- An `issue` asked while retiring is answered by the successor
- The forwarder disables fetch's timeout: a silent long call would otherwise be cut
- Without a reachable engine the process releases its lock and exits with code 1
- The control socket checks no role: that `grants.issue` serves the role supervisor only is the action's schema
- A control request of an unknown kind is answered with an error
- Messages that arrive before the delivery has started set off nothing; the first look finds them

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](message-host.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](session-figures.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)
