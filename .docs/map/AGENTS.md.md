# `AGENTS.md`

The rules every coding agent follows here: dev server, testing, packages, and which document to read when.
Entry: Working rules and documentation index for agents

Agent threads of any role get this file as context, so it keeps to working rules and points to the runbooks under `.docs/` for the rest. It is also the index of the maintained documentation.

Consumes:
- factory/gates.sh as the one check pipeline whose commands it documents
- The documents under `.docs/`, which it indexes by topic

Provides:
- The rules .agents/place.md hands to every agent thread working in this repository
- The documentation index the README links to

Invariants:
- Its table names the documents to read by topic; `.docs/database-setup.md` and `.docs/adr/` are missing from it

Facts:
- Exit status 75 of factory/gates.sh means a broken environment, not a failed test
- The required overrides of the Jupyter web and React components it names are not in the root package.json
- `.docs/module-map.md` and `.docs/map/` are rendered from the repository map and never edited by hand

## Directory

- [`.`](../module-map.md)
