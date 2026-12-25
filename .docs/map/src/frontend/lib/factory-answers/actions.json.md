# `src/frontend/lib/factory-answers/actions.json`

Catalogue of the actions one agent factory version accepts: what each does, its parameters and whether it changes state

The agent factory runs coding agents in the background and is driven by named actions on tasks (one agent's job), waves (tasks reviewed and merged together), plans, brainstorms, scouts and workspaces. This data file describes those of one factory version for the frontend side, in the same words that version's own help action uses: a one-line summary, a help text with the answer's shape and the refusals, and a JSON Schema of the parameters. A frontend test checks the calls the app builds against it.

Consumes:
- The agent factory's action contract: names, parameters, answers and refusals here describe the factory's behaviour and do not define it

Provides:
- Per action name (`<area>.<verb>`, plus the bare `help` and `insights`): `summary`, `help`, a `params` JSON Schema and the `mutates` flag
- The refusals and the answer shape of an action in prose, where its `help` states them

Invariants:
- It is the unedited output of the factory CLI's `actions --json`: a change of an action's parameters or help in `packages/agent-factory` needs it written again
- Every `params` is an object schema with `additionalProperties: false`, so an unknown top-level parameter is invalid
- `help` is markdown bullets in one string, with `\n` between lines and two-space indents for sub-bullets

Facts:
- `scripts/sync-factory-answers.sh` writes it from an installed release; for a package not released yet, redirect the output of `packages/agent-factory/src/cli.ts actions --json` into it
- `mutates` does not follow from the verb: `workspaces.get`, `workspaces.list` and `notices.pending` are true
- `settings.set` is always refused, hence `mutates: false`: settings change only by a commit of factory.yaml on the default branch
- The schemas are looser than the rules: they do not enforce "exactly one of" conditions (task by `id` or by `wave` and `key`) nor that a wave needs tasks, a goal or both, so a schema-valid call can still be refused
- `repo` is mostly in `required` although its description names the current directory as default: a caller validating against the schema must send it
- `tasks.start` lists tier `huge` in its schema while its help allows only mini, small and big for either role
- The task schema (`change`, `contracts`, `tests`) and the model and role overrides are repeated in full in several actions, without `$ref`

## Directory

- [`src/frontend/lib/factory-answers/`](../factory-answers.md)
