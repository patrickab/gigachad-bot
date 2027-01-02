# `scripts/sync-factory-answers.sh`

Writes the files generated from the factory's and genai-host's answer sources, or checks that they are current.

The backend and the frontend need the shapes of the agent factory's and genai-host's answers without depending on those packages, so generated files are committed. It first has the factory's model generator write the backend's Python models and the factory's published types, then writes the frontend's copies of what the factory publishes, and last the tables by which the frontend checks the factory's answers at run time. The `openapi` step of `factory/gates.sh` fails while one is stale.

Consumes:
- `packages/agent-factory/scripts/generate-models.ts`, which reads the `answer-schemas.ts` of the factory and of genai-host and the agents' contracts in `agents/contracts`
- `packages/agent-factory/src`: the published `.ts` files and the output of `cli.ts actions --json`
- `packages/agent-factory/scripts/generate-answer-tables.ts`, which reads the `FactoryAnswers` types in `src/frontend/lib/domain/factoryAnswers.ts` together with the copies
- Bun and the root node_modules

Provides:
- The generated `src/lib/factory_client/generated_models.py`, `src/lib/model_access/generated_models.py` and `packages/agent-factory/src/generated-answers.ts`
- `answers.ts`, `generated-answers.ts`, `answer-samples.ts`, `detail-text.ts`, `actions.json`, `action-names.ts` (the `FactoryActionName` union) and `answer-tables.ts` in `src/frontend/lib/factory-answers/`
- `--check`: writes nothing in the checkout, exits 1 and names each stale file with the command that repairs it

Invariants:
- A written file depends on the checkout alone: no installed release, commit hash or factory state goes into it
- The model generator runs before the copies, since the frontend copies the generated-answers.ts it writes
- The tables are generated after the copies are settled, since their generator reads the copies in the checkout

Facts:
- A new published `.ts` file is one entry in `answer_files`; a new schema source or Python module is an entry in the generator's `PYTHON_MODULES`
- The action names are taken from the keys of actions.json, so the actions output must be one JSON document
- With `--check` and stale copies, the tables are compared with ones built from those stale copies
- An answer type the table generator cannot express, or one whose import does not resolve, fails the script
- Editing the script while it runs breaks that run: bash reads it as it goes

## Directory

- [`scripts/`](../scripts.md)
