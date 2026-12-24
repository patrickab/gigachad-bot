# `db/schema/0027_user_settings.sql`

Gives each user one flexible settings record that holds only what the user changed.

A new setting needs no schema step. The record replaces the single column for the animated background, whose value it carries over.

Consumes:
- The column of 0019_user_animated_background.sql, which it drops

Provides:
- Changed settings by name, read and written by the user settings library

Invariants:
- The defaults belong to the frontend: a missing setting means unchanged, not off

Facts:
- Changing a default in the frontend changes it for every user who never touched that setting

## Directory

- [`db/schema/`](../schema.md)
