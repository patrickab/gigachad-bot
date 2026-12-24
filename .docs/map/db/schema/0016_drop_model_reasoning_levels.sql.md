# `db/schema/0016_drop_model_reasoning_levels.sql`

Drops the stored cache of model reasoning levels.

Consumes:
- The table of 0007_model_reasoning_levels.sql

Facts:
- Reasoning levels come from the Pi gateway's model catalogue and are cached in the process, so nothing about them is stored

## Directory

- [`db/schema/`](../schema.md)
