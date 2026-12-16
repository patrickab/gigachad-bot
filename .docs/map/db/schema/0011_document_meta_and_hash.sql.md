# `db/schema/0011_document_meta_and_hash.sql`

Derived document data next to the content, so hot reads skip parsing or hashing it. Every change is additive: code that…

## Directory

- [`db/schema/`](../schema.md)
