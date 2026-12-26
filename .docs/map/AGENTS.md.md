# `AGENTS.md`

The rules every coding agent follows here: dev server, testing, packages, and which document to read when.
Entry: Working rules and documentation index for agents

Agent threads get this file as context, so it keeps to working rules and points to the runbooks under `.docs/` for the rest. It is also the index of the maintained documentation.

Consumes:
- factory/gates.sh as the one check pipeline whose commands it documents
- The documents under `.docs/`, which it indexes by topic

Provides:
- The rules .agents/place.md hands to agent threads working in this repository
- The documentation index the README links to

Invariants:
- Its table names the documents to read by topic; `.docs/database-setup.md` and `.docs/adr/` are missing from it

Facts:
- `src/frontend` stays outside the root Bun workspace on purpose, keeping the frontend's packages out of the root `node_modules` that production's genai-host and Pi engine run from
- Exit status 75 of factory/gates.sh means a broken environment, not a failed test
- The required overrides of the Jupyter web and React components it names are in src/frontend/package.json, not in the root package.json
- `.docs/module-map.md` and `.docs/map/` are rendered from the repository map and never edited by hand

## Directory

- [`.`](../module-map.md)
