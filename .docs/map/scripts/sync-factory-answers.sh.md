# `scripts/sync-factory-answers.sh`

Writes the frontend's copies of the factory's answer types, samples, detail texts and action lists, or checks them.

The frontend needs the agent factory's types and shared texts at build time without depending on the factory package, so the copies are committed. They are written from `packages/agent-factory` of the same checkout, and the `openapi` step of `factory/gates.sh` fails while one is stale.

Consumes:
- `packages/agent-factory/src`: the published `.ts` files and the output of `cli.ts actions --json`
- Bun and the root node_modules

Provides:
- `answers.ts`, `answer-samples.ts`, `detail-text.ts`, `actions.json` and `action-names.ts` (the `FactoryActionName` union) in `src/frontend/lib/factory-answers/`
- `--check`: writes nothing in the checkout, exits 1 and names each stale copy with the command that repairs it

Invariants:
- A copy depends on the checkout alone: no installed release, commit hash or factory state goes into it

Facts:
- A new published `.ts` file is one entry in `answer_files`
- The action names are taken from the keys of actions.json, so the actions output must be one JSON document
- Editing the script while it runs breaks that run: bash reads it as it goes

## Directory

- [`scripts/`](../scripts.md)
