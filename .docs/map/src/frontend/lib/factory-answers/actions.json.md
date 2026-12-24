# `src/frontend/lib/factory-answers/actions.json`

Catalogue of every action the agent factory accepts: what it does, its parameters and whether it changes state

The agent factory runs coding agents in the background and is driven by named actions on tasks (one agent's job), waves (tasks reviewed and merged together), plans, brainstorms, scouts and workspaces. This data file describes each of them for the frontend side, in the same words the factory's own help action uses: a one-line summary, a help text with the answer's shape and the refusals, and a JSON Schema of the parameters.

Consumes:
- The agent factory's action contract: names, parameters, answers and refusals here describe the factory's behaviour and do not define it

Provides:
- Per action name (`<area>.<verb>`, plus the bare `help` and `insights`): `summary`, `help`, a `params` JSON Schema and the `mutates` flag
- The only place in this directory's data where refusals and the answer shape of an action are described in prose, inside `help`

Invariants:
- Every `params` is an object schema with `additionalProperties: false`, so an unknown top-level parameter is invalid
- `help` is markdown bullets in one string, with `\n` between lines and two-space indents for sub-bullets

Facts:
- `mutates` does not follow from the verb: `workspaces.get` and `workspaces.list` are true (they restart interrupted work or release idle workspaces), `notices.pending` is true because it claims what it answers
- `settings.set` is always refused, hence `mutates: false`: settings change only by a commit of factory.yaml on the default branch
- The schemas are looser than the rules: "exactly one of" conditions (task by `id` or by `wave` and `key`; `grant` or `session`; tasks or goal of a wave) stand only in `help`, so a schema-valid call can still be refused
- `repo` is mostly in `required` although its description names the current directory as default: a caller validating against the schema must send it
- `tasks.start` lists tier `huge` in its schema while its help allows only mini, small and big for either role
- `repair: true` is an optional extra flag, set only on `tasks.update`, `waves.add` and `plans.finish`; its meaning is not explained in the file
- The task schema (`change`, `contracts`, `tests`) and the model and role overrides are repeated in full in several actions, without `$ref`

## Directory

- [`src/frontend/lib/factory-answers/`](../factory-answers.md)
