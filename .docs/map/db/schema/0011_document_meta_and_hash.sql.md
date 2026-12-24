# `db/schema/0011_document_meta_and_hash.sql`

Stores derived data beside documents, a content hash and chat tree details, so frequent reads stay cheap.

Listing chats or finding a PDF's annotations needed the whole content parsed or hashed on each request. With the derived values in the row, these reads leave the content alone.

Consumes:
- The documents and assets tables

Provides:
- A SHA-256 of each document kept by PostgreSQL itself, by which PDF annotation canvases are keyed
- Chat tree metadata written by the chat store together with the content

Invariants:
- Chat metadata is stamped with the row version it describes; a missing or stale value is derived from the content on the next read and stored back

Facts:
- Large content is stored uncompressed on purpose, so a byte range read fetches only the chunks it covers; this holds for values written after the step
- Adding the generated hash rewrites the whole documents table once

## Directory

- [`db/schema/`](../schema.md)
