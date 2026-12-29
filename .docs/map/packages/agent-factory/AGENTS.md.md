# `packages/agent-factory/AGENTS.md`

The rules every change to the agent factory must keep: design, safety, tests, code layout and stored formats.

Read by whoever changes the factory's own code, before the change. It says which properties must survive (one gated way onto a branch, delivery exactly once, separate forms for agents and people), where a new module belongs and how a format or an interface between releases may change. What the factory is stays in the README, and how its events look in the views document.

Consumes:
- The code locations it names for each decision gate (where a model, tier, thinking level or stage is chosen): moving one of those functions makes the list wrong
- The command lines of the CLI, the wave runner and the task runner, which it lists as interfaces between releases
- The runner entries under `src/`, which it lists by path
- The table of `CentralRules` fields in `.docs/central-worktree.md`, which it requires to change with those fields

Provides:
- The area directories and their one-way import order, from shared helpers up to the Pi extension and entry points
- Which published top-level modules every tier may import, and that a published type with a schema is generated from `answer-schemas.ts`, never hand-written in `answers.ts`
- How a new action, namespace of actions or agent role is added
- The boundaries around `src/pi/` (no import of it or of a Pi package from outside), `src/central-worktree/` (knows no kind) and `src/wave-graph/` (pure rules)
- Who holds the message pools, the one home of their addresses and how a new kind of pool is added
- The procedure for a stored-format change and the compatibility rules for published answers and interfaces between releases
- The rules for simplicity, comments and file headers, cost accounting and tests
- Which document of the package to read and keep current for a change to planning or to central branches and workspaces

Invariants:
- What lands on a target holds the target's tip and passed the gates on exactly that tree; only `workspaces.land` with `skipGates` lands ungated
- Whoever approves a change did not write it
- Delivery is exactly once per event, also across restarts
- A step that changes a worktree is all or nothing
- The import order written here agrees with the tier table that `src/area-order.test.ts` enforces

Facts:
- Until a release is promoted the landed code runs nowhere, so a reader of the previous release must still read what the new one writes, or rollback is lost
- After a rollback an older release is called by newer code, so the interfaces between releases must hold in both directions
- `src/task/coder-messages.ts` must not be moved or renamed: a release root without it counts as having runners that fetch no pool message
- A runner is spawned by its entry's absolute path in the release's folder, never through `current`: its command line is what records the release and keeps it from deletion
- A failed one-time format script is never run again: the old release stays current and the supervisor repairs by hand
- An app preview names its own variables in `FACTORY_SANDBOX_ENV`; its reads answer from recorded state and start no catch-up work, while a landing or task it asks for runs for real
- Tests, test kits, scenarios and `scripts/` are exempt from the import order check
- Plain `bun test` output is rewritten to a wrong summary by an output filter on some machines: single files are run with `env bun test <file>`
- A module that imports a further function of Pi's library as a value must list it in `src/pi/test-preload.ts`, or tests fail on a missing export

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
