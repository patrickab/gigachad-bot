# `AGENTS.md`

The rules every coding agent follows here: dev server, testing, packages, and which document to read when.
Entry: Working rules and documentation index for agents

Agent threads of any role get this file as context, so it holds only what applies to every task and points to the runbooks under `.docs/` for the rest. It is also the index of the maintained documentation.

Consumes:
- factory/gates.sh as the one check pipeline whose commands it documents
- The documents under `.docs/`, which it indexes by topic

Provides:
- The rules .agents/place.md hands to every agent thread working in this repository
- The documentation index the README links to

Invariants:
- Every maintained document is listed in its table with what to read it for

Facts:
- Exit status 75 of factory/gates.sh means a broken environment, not a failed test
- The required overrides of the Jupyter web and React components it names are not in the root package.json
- `.docs/module-map.md` and `.docs/map/` are rendered from the repository map and never edited by hand

## Directory

- [`.`](../module-map.md)
