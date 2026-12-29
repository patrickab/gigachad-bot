# `db/schema/0059_model_default_keys.sql`

Schema step that removes retired keys from each user's stored default models.

The settings sync refuses a file that holds any key but the current ones.

Consumes:
- The document `model/model-defaults.yaml` of each user

Provides:
- Stored defaults without `default_model`, `sandbox_model`, `omp_model` and `memory_model`, with their continuation lines

Invariants:
- `updated_at` stays: the settings sync dates the user's choice by it, and a newer date would beat a real choice made elsewhere

Facts:
- It edits the YAML text by regular expression, raises the version of changed rows only and writes no change log row

## Directory

- [`db/schema/`](../schema.md)
