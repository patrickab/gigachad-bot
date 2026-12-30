# `src/frontend/lib/factory-answers/actions.json`

Catalogue of the actions the agent factory accepts: what each does, its parameters and whether it changes state

The agent factory runs coding agents in the background and is driven by named actions on tasks (one agent's job), waves (tasks reviewed and merged together), plans, brainstorms, scouts and workspaces. This data file describes those of `packages/agent-factory` for the frontend side, in the same words that package's own help action uses: a one-line summary, a help text with the answer's shape and the refusals, and a JSON Schema of the parameters. A frontend test checks the calls the app builds against it.

Consumes:
- The agent factory's action contract: names, parameters, answers and refusals here describe the factory's behaviour and do not define it

Provides:
- Per action name (`<area>.<verb>`, plus the bare `help` and `insights`): `summary`, `help`, a `params` JSON Schema, the `mutates` flag and on repair actions, which the supervisor's `factory` tool does not offer, `repair`
- The refusals and the answer shape of an action in prose, where its `help` states them

Invariants:
- It is the unedited output of `packages/agent-factory/src/cli.ts actions --json`: a change of an action's parameters or help needs it written again, and the `openapi` gate step fails until then
- Every `params` is an object schema with `additionalProperties: false`, so an unknown top-level parameter is invalid
- `help` is markdown bullets in one string, with `\n` between lines and two-space indents for sub-bullets

Facts:
- `scripts/sync-factory-answers.sh` writes it from the package of the same checkout, so an installed release can accept other actions or parameters
- `mutates` does not follow from the verb: `workspaces.get`, `workspaces.list` and `notices.pending` are true
- The schemas are looser than the rules: they do not enforce the commit title rule that title descriptions state, "exactly one of" conditions (task by `id` or by `wave` and `key`) nor that a wave needs tasks, a goal or both, so a schema-valid call can still be refused
- `repo` is mostly in `required` although its description names the current directory as default: a caller validating against the schema must send it
- `tasks.start` lists the tiers `cheap` and `huge` in its schema while its help allows only mini, small and big for either role
- The task schema (`change`, `contracts`, `tests`) and the model and role overrides are repeated in full in several actions, without `$ref`

## Directory

- [`src/frontend/lib/factory-answers/`](../factory-answers.md)
