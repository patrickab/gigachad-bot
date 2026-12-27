# `packages/agent-factory/src/agent-call.ts`

Command that runs one factory tool call for an agent thread, in a process of its own, and prints the result.
Entry: One factory tool call of an engine thread, started by the tool server

The factory's tool server starts it as a child process for each factory tool call of an engine thread (an agent session held by the Pi engine service). It works out who is calling from the session id, checks that the caller's role may use the tool, and runs it in the caller's workspace. It is separate from the factory's main command line because no other command needs the tool table.

Consumes:
- Arguments `<tool> --session <session id>`, and the tool's params as JSON on stdin; the id is the engine's, for a bound supervisor gigachad's id of its thread
- The session's thread record or supervisor binding: it gives the role, the workspace and which tool table applies
- The agent and supervisor tool tables, plus the per-role tool list that decides what a role may call
- The way out of a session's read-only view (`base/read-only-view.ts`), for a call whose tool server runs in one

Provides:
- One JSON line `{text, isError, images?}` on stdout with exit code 0, also when the tool fails or is refused
- Exit code 2 with a usage line on stderr for wrong arguments
- Started in a session's read-only view of its workspace, the call runs again outside it as a user service and passes on that process's exit code

Invariants:
- A thread record wins over a supervisor binding when a session has both
- A tool runs only when it is in the caller's table and in its role's tool list; a session with neither record nor binding is refused
- Stdout carries nothing but the result object
- Its arguments and output must stay compatible across releases: the tool server of the current release starts the copy of the release that launched the thread
- It loads no Pi library through the factory's own modules, since every tool call pays for what it loads

State:
- Per process only: before the tool runs it changes the working directory to the caller's workspace and, for a caller with a thread record, sets the assignment environment variable

Facts:
- Callers must read `isError`, not the exit code: a thrown error, even unparsable params, is turned into an error result with exit 0
- A call in a read-only view that cannot leave it answers an error result only where a git repository is mounted read-only; elsewhere it runs where it is
- The assignment variable points at the thread record's file, where tools look up agent values; a supervisor call leaves it untouched
- SIGTERM is how the tool server aborts a call: it triggers the tool's abort signal, which ends the child processes of tools that pass it on (such as git and bash); the app and browser tools ignore it, so their commands run on

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/actions/agent-tools.ts`](actions/agent-tools.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](base/engine.ts.md)
- [`packages/agent-factory/src/base/read-only-view.ts`](base/read-only-view.ts.md)
- [`packages/agent-factory/src/base/thread-record.ts`](base/thread-record.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)
