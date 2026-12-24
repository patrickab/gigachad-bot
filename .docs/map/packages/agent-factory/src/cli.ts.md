# `packages/agent-factory/src/cli.ts`

The `factory` command: runs any factory action from the shell and answers as text or JSON.
Entry: The `factory` command line

It puts every action of the factory core on the command line. The Pi plugin runs its tool calls through it too, as separate processes, and a process of an older release has the work of its starts done through it.

Consumes:
- The action table and dispatcher of the factory core
- The caller's role, own wave and Pi session from environment variables; without a role the caller counts as supervisor
- Action parameters as one JSON argument, or from stdin with `-`

Provides:
- A shell form of every action: the agent's text by default, the full result with `--json`
- Machine modes, one JSON document on stdout: `--tool` with role check and card, `--call` without either, `--view` to render a known result
- The description and schema of the factory tool for the caller's role
- A way to run any command while holding a test slot (`factory slot`)

Invariants:
- Exit code 2 means invalid parameters or usage, 1 any other failure of an action
- In the `--tool`, `--call` and `--view` modes a failure is JSON on stdout, not text on stderr
- Older releases call `--call`: its params and answer stay readable for them

Facts:
- `--call` checks no role: a call that must respect the caller's role goes through `--tool`
- SIGINT aborts the running action through its abort signal, needed because waiting for tasks can block for an hour
- An action without a text view prints JSON even without `--json`
- `factory slot` answers 127 when running the command throws

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](actions/action.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](actions/factory-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agents/agent-roles.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)
- [`packages/agent-factory/src/core.ts`](core.ts.md)
- [`packages/agent-factory/src/pool/test-slots.ts`](pool/test-slots.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](views/agent-view.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](wave/orchestrator.ts.md)
