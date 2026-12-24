# `db/schema/0004_canvas_mutation_log.sql`

Adds the ordered log of single canvas edits that lets several devices draw on one canvas together.

The canvas itself stays a document; this log holds the strokes, frames, attachments and texts added or removed since, so others can replay just the edits they lack.

Consumes:
- The canvas's document row, whose lock puts edits in order
- The change log, whose notification wakes waiting canvas streams

Provides:
- Replay of a canvas's edits by revision and position

Invariants:
- A canvas's revision is its highest logged batch
- The edit's id is the primary key, so a repeated edit is stored once
- An upsert has a value, a delete has none

Facts:
- The log follows its canvas through renames and is deleted with it

## Directory

- [`db/schema/`](../schema.md)
