# `packages/memory-store/ts/repo_map/DECISIONS.md`

Generated log of design decisions for the repository map, the memory store and the agent factory, with reasons.

Records why these systems are built as they are, one numbered decision per section with its reason and the idea, question or plan it came from. It is rendered from a plan's brainstorm (the record of ideas, questions and decisions behind a plan) when the plan lands, so it covers far more than the repository map: factory plans, supervisor notices, plan cards and the web frontend appear too.

Consumes:
- The decision log of a plan's brainstorm, from which the file is generated

Provides:
- The reasons behind choices a reader would otherwise undo, such as notes living outside the repository and one store per repository

Invariants:
- Decisions are edited in the brainstorm, never in this file

Facts:
- Later decisions overrule earlier ones without the earlier entry being marked: read to the end before relying on one
- Several entries do not describe the present code: decision 28 drops rendering the map into the repository, while the README documents a render command that writes to `.docs`
- Decisions of one wave appear more than once under different numbers where its lead restated them
- File paths in the entries are those of the former separate repositories (repo-map, memory-store, agent-factory-dev), not of this one

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
