# `db/schema/0001_postgres_storage.sql`

Creates the base tables: users, devices, documents, binary assets, vault folders and the change log.

Everything a user stores is a row owned by that user: text and JSON as documents, uploads and extracted files as assets. The change log records each write so a user's other devices can catch up.

Consumes:
- The pgcrypto extension

Provides:
- The user row every later per-user table refers to, identified by its Tailscale login
- Path-like keys unique per user, which other tables reference to follow renames and deletes

Invariants:
- A document key is never empty and has no `.` or `..` segment
- Deleting a user deletes everything the user owns

Facts:
- Asset kinds, resource kinds and operations are check constraints: a new kind needs a schema step that replaces the constraint
- File content lives in the database itself, not on disk

## Directory

- [`db/schema/`](../schema.md)
