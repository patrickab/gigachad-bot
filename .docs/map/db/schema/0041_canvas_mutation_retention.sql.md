# `db/schema/0041_canvas_mutation_retention.sql`

Schema step that marks which rows of the canvas edit log may be pruned later.

Consumes:
- The canvas mutation log table

Provides:
- A prunable flag, true for rows logged from this step on, and an index over the prunable rows

Facts:
- Rows that existed when the step ran stay marked to keep
- Two schema steps share the number 0041; steps apply in file name order

## Directory

- [`db/schema/`](../schema.md)
