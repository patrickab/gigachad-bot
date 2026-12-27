# `packages/agent-factory/src/cli.ts`

The `factory` command: runs any factory action from the shell and answers as text or JSON.
Entry: The `factory` command line

It puts every action of the factory core on the command line. The Pi plugin and the agents' tools run the factory actions they need through it too, as separate processes, and a process of an older release has the work of its starts done through it.

Consumes:
- The dispatcher of `actions/action-loading.ts`, which loads the called action's namespace; the whole action table and the factory tool's module only where a form needs them
- The caller's role, own wave and Pi session from environment variables; without a role the caller counts as supervisor
- The caller's agent values (its assignment file): for `factory borrow`, and before an action the id of a calling scout
- The machine's core budget for `factory slot` and `factory borrow`
- The way out of a session's read-only view (`base/read-only-view.ts`), for an action called inside one
- Action parameters as one JSON argument, or from stdin with `-`

Provides:
- A shell form of every action: the agent's text by default, the full result with `--json`
- Machine modes, one JSON document on stdout: `--tool` with role check and card, `--call` without either, `--view` to render a known result
- The description and schema of the factory tool for the caller's role
- A way to run any command on cores booked for an agent by the command's use, a probe unless `--use` says otherwise (`factory slot`)
- A probe in a prepared folder borrowed at the caller's HEAD commit, for reading agents of the factory only (`factory borrow`)
- An action called in a session's read-only view of its workspace runs outside it; `factory actions`, `--view` and the commands of `slot` and `borrow` stay inside

Invariants:
- For an action, exit code 2 means invalid parameters or usage, 1 any other failure; `factory slot` and `factory borrow` pass on the exit code of the command they ran
- In the `--tool`, `--call` and `--view` modes a failure is JSON on stdout, not text on stderr; exceptions: more than one positional argument after the action (usage text on stderr, exit 2) and a malformed assignment file, which throws before the action
- Older releases call `--call`: its params and answer stay readable for them
- A role that borrows folders needs an agent value naming whom it works for: without one `factory borrow` refuses it
- A command an agent chose (`slot`, `borrow`) never leaves the read-only view
- The `--call` form loads no other action's namespace, as programs read through a fresh process each time: a static import here of the whole table or of the factory tool's module would undo that

Facts:
- A scout thread's id is only among its agent values; the command copies it into its own environment before an action, where the refusal of a scout's scout looks
- `--call` checks no role: a call that must respect the caller's role goes through `--tool`
- The first SIGINT sets the abort signal handed to the action, needed because waiting for tasks can block for an hour; an action that does not read the signal runs on, and `--view` gets none
- An action without a text view prints JSON even without `--json`
- `factory slot` and `factory borrow` answer 127 when running the command throws, a refused borrow included; an unknown `--use` answers 2
- `--use` counts only as the first argument of `factory slot`: anything later belongs to the command
- `--help` or `-h` in place of the command of `factory slot` or `factory borrow` prints the usage and books nothing; later ones belong to the command

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/actions/action-loading.ts`](actions/action-loading.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](actions/action.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](actions/factory-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agents/agent-roles.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](base/agent-values.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](base/engine.ts.md)
- [`packages/agent-factory/src/base/read-only-view.ts`](base/read-only-view.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)
- [`packages/agent-factory/src/core.ts`](core.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](pool/core-budget.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](task/prepare-branch.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](views/agent-view.ts.md)
