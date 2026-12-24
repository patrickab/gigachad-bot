# `db/schema/0001_postgres_storage.sql`

Creates the base tables: users, devices, documents, binary assets, vault folders and the change log.

What a user stores in the database is a row owned by that user: text and JSON as documents, uploads and extracted files as assets. The change log records each write so a user's other devices can catch up.

Consumes:
- The pgcrypto extension

Provides:
- The user row later per-user tables refer to, directly or through a document, identified by its Tailscale login
- Path-like keys unique per user, which other tables reference to follow renames and deletes

Invariants:
- A document key is never empty and has no `.` or `..` segment
- Deleting a user deletes the rows the user owns

Facts:
- Asset kinds, resource kinds and operations are check constraints: a new kind needs a schema step that replaces the constraint
- The content of documents and assets lives in the database itself; PDFs and files extracted from them are also copied to disk

## Directory

- [`db/schema/`](../schema.md)
