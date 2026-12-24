# `db/schema/0018_repositories.sql`

Creates the cached list of code folders on the host in which an agent session can start.

Walking the home directory for checkouts on each request is slow, so a sweep stores what it finds here and requests read only the table.

Consumes:
- The sweep of the repository index library, which rewrites the rows each time

Provides:
- The folders in the order they were found: ~/git, ~/dev, then deeper checkouts

Facts:
- It belongs to the host, not to a user
- It is a cache of the disk: a row edited by hand is lost at the next sweep
- The folder name is the key, so two checkouts of the same name cannot both be listed under it

## Directory

- [`db/schema/`](../schema.md)
