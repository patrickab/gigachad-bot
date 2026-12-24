# `db/schema/0007_model_reasoning_levels.sql`

Superseded table that cached which reasoning levels each model offers; a later step drops it.

Provides:
- The table 0016_drop_model_reasoning_levels.sql expects to exist when it drops it

Facts:
- The table does not exist in a current database: reasoning levels come from the model gateway's catalogue

## Directory

- [`db/schema/`](../schema.md)
