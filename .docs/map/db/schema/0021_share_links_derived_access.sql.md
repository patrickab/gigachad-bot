# `db/schema/0021_share_links_derived_access.sql`

Stops storing whether a share link allows viewing or editing; the kind of resource decides it.

Consumes:
- The table of 0020_share_links.sql

Facts:
- The rule lives in the share links library: changing what a link allows is a code change that applies to existing links at once

## Directory

- [`db/schema/`](../schema.md)
