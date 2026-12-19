# `DECISIONS.md`

Log of the factory's planning decisions that shaped repo-map and its neighbours, generated from a brainstorm.

A generated render of decision records from the factory's brainstorm: stores per repository, memory-store dependency, map cleanup, plan landing. Most entries concern the factory, not repo-map code. Its own header says to edit decisions in the brainstorm, not here.

Consumes:
- The factory's brainstorm decision log (generated, not hand-edited)

Provides:
- Rationale for repo-map being a small plugin of memory-store, stores under ~/.pi/memory_store, and the module map ignore layers (decisions 1-3, 14, 15)

Facts:
- Another decision in the log says this tracked file was to be deleted; it is still present in this tree
- Not read by any code

## Directory

- [`.`](../module-map.md)
