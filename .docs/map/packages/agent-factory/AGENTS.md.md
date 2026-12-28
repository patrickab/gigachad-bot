# `packages/agent-factory/AGENTS.md`

The rules every change to the agent factory must keep: design, safety, tests, code layout and stored formats.

Read by whoever changes the factory's own code, before the change. It says which properties must survive (one gated way onto a branch, delivery exactly once, separate forms for agents and people), where a new module belongs, how a format or an interface between releases may change and when temporary takeover code may be deleted. What the factory is stays in the README, and how its events look in the views document.

Consumes:
- The code locations it names for each decision gate (where a model, tier, thinking level or stage is chosen): moving one of those functions makes the list wrong
- The command lines of the CLI, the wave runner and the task runner, which it lists as interfaces between releases
- The runner entries under src/, which it lists by path with who starts them
- The table of `CentralRules` fields in `.docs/central-worktree.md`, which it requires to change with those fields

Provides:
- The area directories and their one-way import order, from shared helpers up to the Pi extension and entry points
- Which published top-level modules every tier may import: answers.ts, generated-answers.ts, answer-schemas.ts and detail-text.ts, which import no area
- That a published type or enumeration with a schema is defined in answer-schemas.ts, generated into generated-answers.ts by `scripts/sync-factory-answers.sh` and never hand-written in answers.ts
- How a new action or namespace of actions is registered, and that a large module only one action needs is imported inside that action's run, so reads in a new process stay light
- The rule for shared code of central branches: it knows no kind, code outside src/central-worktree imports its operations from central.ts alone, and a rule all kinds share is tested in kinds.test.ts only
- The separation of the pure link rules in src/wave-graph from src/central-worktree: neither imports the other, and wave-graph imports nothing else of the package but base/util.ts and answers.ts
- Where the graph of waves is written, where authors' rights and the caller's identity are decided, and the one home of the prompt on links
- Who holds the message pools, the one client, the one home of their addresses and how a new kind of pool is added
- That a task's host (its runner, or the user's Pi holding the task's lock, never both) alone fetches and confirms its coder's messages, and what a runner's inbox file may carry
- When the remaining takeover code of the switch from the old coder tools may be deleted
- The rule for comments and file headers: a header states purpose, reasons, invariants and traps, and whoever changes a file keeps its header true
- The procedure for a stored-format change: a one-time script that a release promotion runs once
- The compatibility rule for published answers: additive changes only, a break raises that answer's version and regenerates the committed shapes
- The interfaces through which one release (the factory's code as one landed commit) starts work in another, and the rule to change them additively
- The test policy: few tests, through the surface users rely on, faking only boundaries the factory does not own
- Which document of the package to read before a change of planning or of central branches and workspaces, and to keep current with it

Invariants:
- What lands on a target holds the target's tip and passed the gates on exactly that tree (a task's or chat's one commit, a wave's or plan's merge commit); only `workspaces.land` with `skipGates` lands ungated, and the rendered map and changelog join a landing after its gates
- Whoever approves a change did not write it
- The import order written here agrees with the tier table that `src/area-order.test.ts` enforces

Facts:
- The import order test does not check that code outside src/central-worktree imports only central.ts
- New runners start from the promoted release, not from landed code, so a reader of the previous release must still read what the new one writes, or rollback is lost
- After a rollback a newer chat calls an older release, so the interfaces between releases must hold in both directions
- It forbids moving `src/task/coder-messages.ts`, by whose presence a release was told to have runners that fetch pool messages; the factory's code here no longer checks for that file, older releases do
- The factory reads the release a wave runs on from its runner's command line, which also protects that release from deletion: spawning the runner through the `current` link would lose both
- A failed one-time format script is never run again: the old release stays current and the supervisor repairs by hand
- A break in the brainstorm answer also raises the version of the waves listing, which nests it
- Tests, test kits, scenarios and `scripts/` are exempt from the import order check
- Plain `bun test` output is rewritten to a wrong summary by an output filter on some machines: single files are run with `env bun test <file>`
- A module that imports a further function of Pi's library as a value must list it in `src/pi/test-preload.ts`, or tests fail on a missing export
- An app preview with scratch state names its own variables in `FACTORY_SANDBOX_ENV`; its reads answer from recorded state and start no catch-up work, while a landing or task it asks for runs for real

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
