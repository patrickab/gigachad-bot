# `packages/memory-store/ts/repo_map/DECISIONS.md`

Generated log of design decisions for the repository map, the memory store and the agent factory, with reasons.

Records why these systems are built as they are, one numbered decision per section, nearly all with a reason, and the idea, question or plan it came from. Its header says it was generated from a plan's brainstorm (the record of ideas, questions and decisions behind a plan) when the plan landed; no code in this repository writes it now. It covers far more than the repository map: factory plans, supervisor notices, plan cards and the web frontend appear too.

Consumes:
- The decision log of a plan's brainstorm, from which the file was generated

Provides:
- The reasons behind choices a reader would otherwise undo, such as notes living outside the repository and one store per repository

Facts:
- Its header asks to edit decisions in the brainstorm and not here, but no code in this repository carries such an edit into the file
- Later decisions overrule earlier ones without the earlier entry being marked: read to the end before relying on one
- Several entries do not describe the present code: decision 28 drops rendering the map into the repository, while the README documents a render command that writes to `.docs`
- Decisions of one wave appear more than once under different numbers where its lead restated them
- Most file paths in the entries are those of the former separate repositories (repo-map, memory-store, agent-factory-dev); those of the web frontend, such as `features/pi/factoryCard.ts`, are relative to this repository's `src/frontend/`

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
